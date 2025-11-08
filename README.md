# DC-IDS

Single entrypoint with Hydra configs and callable runners:
```
poetry install
# Put your CSV at data/raw/Train_Test_Windows_10.csv
poetry run python -m dcids.cli task.name=all
```
