from distutils.core import setup

from catkin_pkg.python_setup import generate_distutils_setup

d = generate_distutils_setup(
    packages=["leap_hardware", "leap_hardware.scservo_sdk"],
    package_dir={"": "src"},
)
setup(**d)
