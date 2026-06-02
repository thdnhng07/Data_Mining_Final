# Data_Mining_Project

## Prequisites

```bash
python -m venv .comp4040_proj
source .comp4040_proj/bin/activate
```

or

```bash
conda create -n "comp4040_proj" python=3.13.5
conda activate comp4040_proj
```
**NOTE: Make sure that your environment is using Python 3.10 - 3.14**
## Installations

1. To install the required libraries
```bash
pip install requirements.txt
```
2. To install vnstock libraries 
For MacOS, copy and paste the commands below
```bash
curl -o vnstock-cli-installer.run  https://vnstocks.com/files/vnstock-cli-installer.run
chmod +x vnstock-cli-installer.run      
./vnstock-cli-installer.run  
```
For Windows, please follow instructions from [vnstock installation for Windows](https://vnstocks.com/onboard-member/cai-dat-go-loi/cai-dat-phan-mem) and copy the commands below:
```bash
pip install --extra-index-url https://vnstocks.com/api/simple vnstock_installer
vnstock-installer
```
If the `vnstock-installer` doesn't work then use thì command:
```bash
python -m vnstock_installer
```
