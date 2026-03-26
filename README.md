# Projeto Abalone - Regressao supervisionada

Projeto em Python para prever a idade do abalone com base em atributos fisicos do dataset Abalone, com interface principal dentro de um Jupyter Notebook.

## O que o projeto faz

- carrega o dataset Abalone a partir de data/abalone.csv
- cria a coluna Age com a formula Rings + 1.5
- analisa valores ausentes e estatisticas descritivas
- gera EDA com graficos salvos em static/generated/
- treina e compara cinco modelos de regressao
- salva o melhor modelo em models/best_model.pkl
- permite previsao manual pela interface do notebook

### Como rodar

```bash
py -3 -m venv .venv
```

```bash
pip install -r requirements.txt
```

Abra o notebook principal [abalone_regression_dashboard.ipynb](C:\Users\giull\Downloads\abalone-regression-project\abalone_regression_dashboard.ipynb) e execute as células.

---
## English US

### About the project

Project focused on **predicting abalone age** through regression.
It implements **supervised regression** models (SVR, Linear Regression, Random Forest, KNN Regressor, Decision Tree) based on the physical attributes of the Abalone dataset.

The goal is to *train and compare each model*, analyze their performance using metrics, and allow manual predictions based on the provided data.

### What's here

- loads the Abalone dataset from data/abalone.csv
- creates the Age column using the formula Rings + 1.5
- analyzes missing values and descriptive statistics
- generates EDA with charts saved in static/generated/
- trains and compares five regression models
- saves the best model in models/best_model.pkl
- allows manual prediction through the notebook interface

### How to run

```bash
py -3 -m venv .venv
```

```bash
pip install -r requirements.txt
```

Open the main notebook [abalone_regression_dashboard.ipynb](C:\Users\giull\Downloads\abalone-regression-project\abalone_regression_dashboard.ipynb) and run the cells.

## Referência / Reference
- Este projeto contou com apoio de Igor Melo e Andrienny.

## Licença / License

MIT