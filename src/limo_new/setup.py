#!/usr/bin/env python3
from distutils.core import setup
from catkin_pkg.python_setup import generate_distutils_setup

d = generate_distutils_setup(
    packages=['limo_new'],   # 包名，与目录 src/limo_new/ 对应
    package_dir={'': 'src'}, # 告诉 distutils 包代码在 src/ 下
)

setup(**d)
