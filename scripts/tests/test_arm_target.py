# Copyright (c) ByteDance Ltd. and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run with Python and Conan 2. No ARM host or dependency builds required."""

import json
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, mock_open, patch

from conan.errors import ConanInvalidConfiguration

Bolt = runpy.run_path(str(Path(__file__).resolve().parents[2] / "conanfile.py"))[
    "BoltConan"
]


class ArmTargetTest(unittest.TestCase):
    def setUp(self):
        self.recipe = SimpleNamespace(
            BOLT_GLOBAL_FLAGS=Bolt.BOLT_GLOBAL_FLAGS,
            settings=SimpleNamespace(os="Linux", arch="armv8"),
            options=SimpleNamespace(arm_target="native"),
            output=Mock(),
            _linux_arm_capabilities=Mock(),
        )
        self.recipe._get_arm_cpu_flags = lambda: Bolt._get_arm_cpu_flags(self.recipe)

    def resolve(self, cross=False):
        with (
            patch.dict(
                Bolt._resolve_arm_target.__globals__,
                {"cross_building": lambda _: cross},
            ),
            patch("platform.machine", return_value="aarch64"),
            patch("platform.system", return_value="Linux"),
        ):
            return Bolt._resolve_arm_target(self.recipe)

    def test_native(self):
        for vl, target in (
            (0, "armv8-a+crc"),
            (16, "armv8-a+crc+sve"),
            (32, "armv8-a+crc+sve -msve-vector-bits=256 -DSVE_BITS=256"),
            (64, "armv8-a+crc+sve"),
        ):
            with self.subTest(vl=vl):
                self.recipe._linux_arm_capabilities.return_value = (True, vl)
                self.assertEqual(
                    self.resolve(), f"{Bolt.BOLT_GLOBAL_FLAGS} -march={target}"
                )

    def test_default_cpu_map(self):
        self.recipe.options.arm_target = "default"
        for midr, target in (
            ("0x480fd020", "-march=armv8.3-a"),
            ("0x410fd0c0", "-mcpu=neoverse-n1"),
            ("0x410fd490", "-mcpu=neoverse-n2"),
            ("0x410fd400", "-mcpu=neoverse-v1"),
            ("0x480fd060", "+sve2-bitperm"),
        ):
            with (
                self.subTest(midr=midr),
                patch("builtins.open", mock_open(read_data=midr)),
            ):
                self.assertIn(target, self.resolve())
        self.recipe._linux_arm_capabilities.assert_not_called()

    def test_cross(self):
        with self.assertRaises(ConanInvalidConfiguration):
            self.resolve(cross=True)
        for mode in ("default", "sve", "sve256"):
            self.recipe.options.arm_target = mode
            flags = self.resolve(cross=True)
            self.assertEqual("+sve" in flags, mode != "default")
            self.assertEqual("-DSVE_BITS=256" in flags, mode == "sve256")
        self.recipe._linux_arm_capabilities.assert_not_called()

    def test_linux_abi(self):
        with patch("ctypes.CDLL") as lib:
            libc = lib.return_value
            libc.getauxval.return_value = 1 << 7
            self.assertEqual(Bolt._linux_arm_capabilities(), (True, 0))
            libc.getauxval.assert_called_with(16)
            libc.prctl.assert_not_called()
            libc.getauxval.return_value = 1 << 22
            libc.prctl.return_value = 0x20020
            self.assertEqual(Bolt._linux_arm_capabilities(), (False, 32))
            libc.prctl.assert_called_with(51, 0, 0, 0, 0)
            libc.prctl.return_value = -1
            with self.assertRaises(ConanInvalidConfiguration):
                Bolt._linux_arm_capabilities()

    def test_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.recipe.source_folder = self.recipe.build_folder = (
                self.recipe.package_folder
            ) = tmp
            self.recipe._arm_target_flags = (
                "-march=armv8-a+sve -msve-vector-bits=256 -DSVE_BITS=256"
            )
            db = root / "compile_commands.json"
            flags = self.recipe._arm_target_flags.split()
            unit = {
                "directory": tmp,
                "file": "bolt/test.cpp",
                "command": "c++ -O3 " + self.recipe._arm_target_flags,
            }
            other = {
                "directory": tmp,
                "file": "bolt/test.cc",
                "arguments": ["c++", *flags[:2], "-D", "SVE_BITS=256"],
            }
            db.write_text(json.dumps([unit, other]))
            Bolt._package_arm_isa(self.recipe)
            self.assertEqual(
                json.loads((root / "res/bolt/arm-isa-v1.json").read_text()), flags
            )
            for args in (
                [],
                ["-march=native"],
                ["-march=armv8-a"],
                ["@flags.rsp"],
                flags + ["-march=armv8-a"],
            ):
                other["arguments"] = ["c++", *args]
                for units in ([other], [unit, other]):
                    db.write_text(json.dumps(units))
                    with self.assertRaises(ConanInvalidConfiguration):
                        Bolt._package_arm_isa(self.recipe)


if __name__ == "__main__":
    unittest.main()
