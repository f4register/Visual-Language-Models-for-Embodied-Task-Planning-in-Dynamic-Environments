from setuptools import setup, find_packages

setup(
    name="vlm_embodied",
    version="1.0.0",
    author="Yuquan Sun",
    author_email="yuq.sun@hotmail.com",
    description="VLM-Embodied: Vision-Language Models for Embodied Task Planning",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/vlm-embodied",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
    install_requires=[
        line.strip() for line in open("requirements.txt").readlines()
    ],
)