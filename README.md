# HiSkill: Empowering LLM Agents with Hierarchical Skill Graphs

## Layout

- `code/`: entry scripts and the `skillgraph/` implementation.
- `resources/data/`: trajectory memories and evaluation split metadata.
- `resources/envs/`: lightweight HiSkill wrappers and the expected location for cloned environment repositories.
- `resources/agent_system/`: ALFWorld environment-manager support used by the entry script.
- `outputs/graphs/`: generated skill graph artifacts produced after running the code.

After environment setup, the expected external environment layout is:

```text
HiSkill/
├── resources/
│   ├── envs/
│   │   ├── WebShop/       
│   │   ├── ScienceWorld/ 
│   │   ├── alfworld/     
│   │   └── webshop/       
```

## Environment

Create the conda environment and install common dependencies:

```bash
conda create -n skill python=3.10 -y
conda activate skill

cd HiSkill
pip install --upgrade pip wheel setuptools
pip install -r requirements.txt
```

Install Java and spaCy resources:

```bash
conda install -y -c conda-forge openjdk=11
python -m spacy download en_core_web_sm
```

Prepare ALFWorld:

```bash
alfworld-download -f
export ALFWORLD_DATA="$HOME/.cache/alfworld"
```

Prepare ScienceWorld:

```bash
cd HiSkill/resources/envs
git clone https://github.com/allenai/ScienceWorld.git
cd ScienceWorld
pip install -e .
```

Prepare WebShop:

```bash
cd HiSkill/resources/envs
git clone https://github.com/princeton-nlp/WebShop.git
cd WebShop
./setup.sh -d all
```


Configure an OpenAI-compatible API:

```bash
export OPENAI_KEY="your_api_key"
export OPENAI_API_BASE="https://your-api-base/v1/"
export GPT_MODEL="your_chat_model"
```

## Run

Run commands from the `HiSkill` root:

```bash
cd HiSkill
```

ALFWorld:

```bash
python code/run_alfworld.py --eval_dataset eval_in_distribution
python code/run_alfworld.py --eval_dataset eval_out_of_distribution
```

WebShop:

```bash
python code/run_webshop.py
```

ScienceWorld:

```bash
python code/run_scienceworld.py --split dev
python code/run_scienceworld.py --split test
```
