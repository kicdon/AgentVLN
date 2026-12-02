from setuptools import find_packages, setup

setup(
    name="agentvln-simulator",
    version="0.1.0",
    description="HA-VLN Habitat simulator bridge",
    package_dir={"": "src"},
    packages=find_packages("src"),
    package_data={"agentvln_sim": ["task.yaml"]},
    python_requires=">=3.8,<3.9",
    install_requires=["numpy==1.23.5", "Pillow==8.4.0"],
    entry_points={"console_scripts": ["agentvln-simulator=agentvln_sim.serve:main"]},
)
