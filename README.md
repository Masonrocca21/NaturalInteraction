# Colombo & Manzoni - Natural Interaction and Affective Computing

This repository contains the source code used for the Natural Interaction and Affective Computing project by Christian Colombo and Matteo Manzoni.

## Requirements

To run the project, you need to have Python 3.9 and the libraries listed in the `requirements.txt` file installed.

You can install the latest version of Python 3.9 for Windows using the following unofficial installer:
[Python 3.9.21](https://github.com/adang1345/PythonWindows/raw/refs/heads/master/3.9.21/python-3.9.21-amd64-full.exe)

If other versions of Python are already installed, you will need to modify the environment variables to ensure that the `python` command refers to correct version. Specifically, you need to add the following paths to the `Path` environment variable:

-   `C:\Users\{username}\AppData\Local\Programs\Python\Python39`
-   `C:\Users\{username}\AppData\Local\Programs\Python\Python39\Scripts`

Once Python is installed, you need to create a virtual environment and install the necessary libraries. To do this, you can run the following commands:

```bash
# Create the virtual environment
python -m venv .venv     # Or python3, depending on the installation

# Activate the virtual environment
.\.venv\Scripts\activate        # Or source bin/activate, depending on the operating system

# Install the necessary libraries
pip install -r requirements.txt
```

These steps need to be performed only once; afterwards, you only need to activate the virtual environment to run the project.

### Using the GPU

If you want to run the project using the GPU, you need to install the version of PyTorch compatible with your graphics card. Here are the instructions for NVIDIA GPUs:

1. Install CUDA Toolkit from the following link: [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads?target_os=Windows&target_arch=x86_64&target_version=11&target_type=exe_local).
2. Follow the instructions to install the CUDA Toolkit.
3. Verify the installed version by running the command `nvcc --version` in the terminal.
4. Install the version of PyTorch compatible with your version of CUDA Toolkit from the official website: [PyTorch](https://pytorch.org/get-started/locally/).
    - From the website, select the desired options, making sure to select the correct version of the CUDA Toolkit.
    - Copy the installation command provided by the website and paste it into the terminal (after activating the virtual environment).
5. Verify the installation by running the command `python -c "import torch; print(torch.cuda.is_available())"` in the terminal.
