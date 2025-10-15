from setuptools import setup, find_packages

setup(
    name='llm-tandem',
    version='0.1.0',
    author='Your Name',
    author_email='your.email@example.com',
    description='A project for training models using Hugging Face libraries.',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        'transformers',
        'datasets',
        'torch',
        'numpy',
        'pandas',
    ],
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.6',
)