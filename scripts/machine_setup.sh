# First ssh into the machine.
# ssh -i ~/.ssh/id_ed25519 t-bobwest@microsoft.com@GCRAZGDL3198.westus2.cloudapp.azure.com

# On the machine, run the following.

tmux

ALIAS=t-bobwest@microsoft.com

echo "export PYTHONPATH=~/github/llm-tandem/src/" >> .bashrc 
source .bashrc

ssh-keygen -t ed25519 -C "${ALIAS}"
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519

cat ~/.ssh/id_ed25519.pub

# Add the key to GitHub on Web interface.

git config --global user.email "${ALIAS}"
git config --global user.name "cervisiarius"
git config pull.rebase false

mkdir github
cd github

git clone git@github.com:ashtonandersonmsr/llm-tandem.git

cd llm-tandem

sudo apt update
sudo apt install python3.10-venv
sudo apt install python3-dev build-essential
sudo apt install git-lfs

git lfs install

python3 -m venv .venv
source .venv/bin/activate

pip install torch==2.7.1
pip install packaging==25.0
pip install wheel==0.45.1
pip install -r requirements.txt 

huggingface-cli login

# Enter the token.

wandb login

# Enter the token.

wget https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin

# Edit line 239 of .venv/lib/python3.10/site-packages/fasttext/FastText.py:
# Change the last line of the `predict` method from
#   `return labels, np.array(probs, copy=False)`
# to
#   `return labels, np.asarray(probs)`

python -m test.tests
