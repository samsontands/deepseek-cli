from setuptools import setup, find_packages

setup(
    name="deepseek-cli",
    version="0.2.0",
    description="A full-featured CLI for the DeepSeek API",
    author="DeepSeek CLI",
    packages=find_packages(),
    install_requires=[
        "httpx>=0.24.0",
        "rich>=13.0.0",
    ],
    python_requires=">=3.10",
    entry_points={
        "console_scripts": [
            "deepseek=deepseek_cli.cli:main",
        ],
    },
)
