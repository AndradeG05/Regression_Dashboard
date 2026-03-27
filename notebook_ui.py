from __future__ import annotations

import base64
from pathlib import Path
from typing import Dict, Iterable

import ipywidgets as widgets
import pandas as pd
from IPython.display import HTML, clear_output, display

from eda import build_eda_assets, get_sex_summary
from predict import get_default_form_values, predict_age, validate_manual_input
from preprocess import (
    get_dataset_preview,
    get_dataset_summary,
    get_descriptive_stats,
    get_missing_values,
    load_dataset,
)
from train_model import BEST_MODEL_PATH, load_training_results, train_and_save_models

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:  # pragma: no cover - notebook fallback
    BASE_DIR = Path.cwd()
NOTEBOOK_CSS_PATH = BASE_DIR / "static" / "notebook_style.css"


def _load_notebook_styles() -> None:
    if NOTEBOOK_CSS_PATH.exists():
        css_content = NOTEBOOK_CSS_PATH.read_text(encoding="utf-8")
        display(HTML(f"<style>{css_content}</style>"))


def _dataframe_to_html(dataframe: pd.DataFrame, index: bool = False) -> str:
    return dataframe.to_html(
        classes="nb-table",
        index=index,
        border=0,
        justify="left",
        na_rep="-",
        float_format=lambda value: f"{value:.3f}",
    )


def _image_to_data_uri(relative_file: str) -> str:
    image_path = BASE_DIR / "static" / relative_file
    if not image_path.exists():
        return ""

    encoded_bytes = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded_bytes}"


def _render_card_grid(summary: Dict[str, object], model_ready: bool) -> widgets.HTML:
    html = f"""
    <div class="nb-hero">
      <div class="nb-copy">
        <p class="nb-eyebrow">Projeto de regressão supervisionada</p>
        <h2>Estimativa da idade do abalone no proprio Jupyter Notebook</h2>
        <p>
          O alvo do problema e <strong>Age = Rings + 1.5</strong>. O atributo
          <strong>Rings</strong> e usado apenas para gerar o alvo e nao participa
          do treinamento, evitando vazamento de dados.
        </p>
      </div>
      <div class="nb-stat-grid">
        <div class="nb-stat-card">
          <span>Registros</span>
          <strong>{summary['rows']}</strong>
          <small>linhas no dataset</small>
        </div>
        <div class="nb-stat-card">
          <span>Idade media</span>
          <strong>{summary['age_mean']}</strong>
          <small>anos estimados</small>
        </div>
        <div class="nb-stat-card">
          <span>Modelo salvo</span>
          <strong>{"Sim" if model_ready else "Nao"}</strong>
          <small>pronto para previsao</small>
        </div>
      </div>
    </div>
    """
    return widgets.HTML(value=html)


def _render_dataset_tab(dataframe: pd.DataFrame) -> widgets.HTML:
    summary = get_dataset_summary(dataframe)
    missing_values = get_missing_values(dataframe).to_dict()
    preview_html = _dataframe_to_html(get_dataset_preview(dataframe), index=False)
    stats_html = _dataframe_to_html(get_descriptive_stats(dataframe), index=True)
    missing_list = "".join(
        f"<li><strong>{column}</strong>: {value}</li>"
        for column, value in missing_values.items()
    )

    html = f"""
    <div class="nb-panel">
      <div class="nb-card-grid">
        <div class="nb-info-card">
          <h3>Resumo</h3>
          <p>{summary['rows']} linhas, {summary['columns']} colunas e {summary['missing_total']} valores ausentes.</p>
        </div>
        <div class="nb-info-card">
          <h3>Idade</h3>
          <p>Media: {summary['age_mean']} | Mediana: {summary['age_median']}</p>
        </div>
        <div class="nb-info-card">
          <h3>Sex mais frequente</h3>
          <p>{summary['most_common_sex']}</p>
        </div>
        <div class="nb-info-card">
          <h3>Preprocessamento</h3>
          <p>One-hot encoding em Sex e padronizacao nas variaveis numericas.</p>
        </div>
      </div>

      <div class="nb-split">
        <div class="nb-table-card">
          <h3>Amostra do dataset</h3>
          <div class="nb-table-wrap">{preview_html}</div>
        </div>
        <div class="nb-info-card">
          <h3>Valores ausentes</h3>
          <ul class="nb-list">{missing_list}</ul>
          <p>Age e criado a partir de Rings + 1.5. Rings foi removido das features do modelo.</p>
        </div>
      </div>

      <div class="nb-table-card">
        <h3>Estatisticas descritivas</h3>
        <div class="nb-table-wrap">{stats_html}</div>
      </div>
    </div>
    """
    return widgets.HTML(value=html)


def _render_eda_tab(dataframe: pd.DataFrame) -> widgets.HTML:
    chart_cards = []
    for asset in build_eda_assets(dataframe):
        chart_uri = _image_to_data_uri(asset["file"])
        chart_cards.append(
            f"""
            <div class="nb-chart-card">
              <h3>{asset['title']}</h3>
              <p>{asset['description']}</p>
              <img src="{chart_uri}" alt="{asset['title']}">
            </div>
            """
        )

    sex_summary_html = _dataframe_to_html(get_sex_summary(dataframe), index=False)
    html = f"""
    <div class="nb-panel">
      <div class="nb-chart-grid">
        {''.join(chart_cards)}
      </div>
      <div class="nb-table-card">
        <h3>Comparacao media entre os grupos de Sex</h3>
        <div class="nb-table-wrap">{sex_summary_html}</div>
      </div>
    </div>
    """
    return widgets.HTML(value=html)


def _metrics_table_rows(metrics: Iterable[Dict[str, object]], best_model: str) -> str:
    rows = []
    for row in metrics:
        row_class = "metric-best" if row["Model"] == best_model else ""
        rows.append(
            f"""
            <tr class="{row_class}">
              <td>{row['Model']}</td>
              <td>{row['MAE']:.4f}</td>
              <td>{row['MSE']:.4f}</td>
              <td>{row['RMSE']:.4f}</td>
              <td>{row['R2']:.4f}</td>
            </tr>
            """
        )
    return "".join(rows)


def _build_training_html(training_payload: Dict[str, object] | None) -> str:
    if not training_payload:
        return """
        <div class="nb-info-card">
          <h3>Nenhum treinamento executado</h3>
          <p>Clique no botao acima para treinar os cinco modelos, comparar as metricas e salvar o melhor pipeline.</p>
        </div>
        """

    metrics_rows = _metrics_table_rows(
        metrics=training_payload["metrics"],
        best_model=training_payload["best_model"],
    )
    notes_html = "".join(f"<li>{note}</li>" for note in training_payload["notes"])
    metrics_chart = _image_to_data_uri(training_payload["artifacts"]["metrics_chart"])
    prediction_chart = _image_to_data_uri(training_payload["artifacts"]["prediction_chart"])
    importance_chart = _image_to_data_uri(
        training_payload["artifacts"]["feature_importance_chart"]
    )

    return f"""
    <div class="nb-panel">
      <div class="nb-card-grid">
        <div class="nb-info-card">
          <h3>Melhor modelo</h3>
          <p>{training_payload['best_model']}</p>
          <small>{training_payload['trained_at']}</small>
        </div>
        <div class="nb-info-card">
          <h3>Treino / teste</h3>
          <p>{training_payload['train_size']} / {training_payload['test_size']}</p>
        </div>
        <div class="nb-info-card">
          <h3>Melhor R2</h3>
          <p>{training_payload['best_metrics']['R2']}</p>
        </div>
        <div class="nb-info-card">
          <h3>Melhor RMSE</h3>
          <p>{training_payload['best_metrics']['RMSE']}</p>
        </div>
      </div>

      <div class="nb-table-card">
        <h3>Tabela de metricas</h3>
        <div class="nb-table-wrap">
          <table class="nb-table metric-table">
            <thead>
              <tr>
                <th>Modelo</th>
                <th>MAE</th>
                <th>MSE</th>
                <th>RMSE</th>
                <th>R2</th>
              </tr>
            </thead>
            <tbody>
              {metrics_rows}
            </tbody>
          </table>
        </div>
      </div>

      <div class="nb-chart-grid">
        <div class="nb-chart-card">
          <h3>Comparacao das metricas</h3>
          <img src="{metrics_chart}" alt="Comparacao das metricas">
        </div>
        <div class="nb-chart-card">
          <h3>Real x previsto</h3>
          <img src="{prediction_chart}" alt="Real x previsto">
        </div>
        <div class="nb-chart-card">
          <h3>Importancia das variaveis</h3>
          <img src="{importance_chart}" alt="Importancia das variaveis">
        </div>
      </div>

      <div class="nb-info-card">
        <h3>Observacoes</h3>
        <ul class="nb-list">{notes_html}</ul>
      </div>
    </div>
    """


def _build_prediction_tab() -> widgets.VBox:
    defaults = get_default_form_values()
    field_style = {"description_width": "130px"}
    full_layout = widgets.Layout(width="100%")

    sex_widget = widgets.Dropdown(
        options=[("M", "M"), ("F", "F"), ("I", "I")],
        value=defaults["sex"],
        description="Sex",
        style=field_style,
        layout=full_layout,
    )
    length_widget = widgets.BoundedFloatText(
        value=float(defaults["length"]),
        min=0.001,
        step=0.001,
        description="Length",
        style=field_style,
        layout=full_layout,
    )
    diameter_widget = widgets.BoundedFloatText(
        value=float(defaults["diameter"]),
        min=0.001,
        step=0.001,
        description="Diameter",
        style=field_style,
        layout=full_layout,
    )
    height_widget = widgets.BoundedFloatText(
        value=float(defaults["height"]),
        min=0.001,
        step=0.001,
        description="Height",
        style=field_style,
        layout=full_layout,
    )
    whole_weight_widget = widgets.BoundedFloatText(
        value=float(defaults["whole_weight"]),
        min=0.001,
        step=0.001,
        description="Whole weight",
        style=field_style,
        layout=full_layout,
    )
    shucked_weight_widget = widgets.BoundedFloatText(
        value=float(defaults["shucked_weight"]),
        min=0.001,
        step=0.001,
        description="Shucked weight",
        style=field_style,
        layout=full_layout,
    )
    viscera_weight_widget = widgets.BoundedFloatText(
        value=float(defaults["viscera_weight"]),
        min=0.001,
        step=0.001,
        description="Viscera weight",
        style=field_style,
        layout=full_layout,
    )
    shell_weight_widget = widgets.BoundedFloatText(
        value=float(defaults["shell_weight"]),
        min=0.001,
        step=0.001,
        description="Shell weight",
        style=field_style,
        layout=full_layout,
    )

    predict_button = widgets.Button(description="Prever idade", icon="search")
    predict_button.add_class("nb-action-button")

    result_output = widgets.Output()
    fields = [
        sex_widget,
        length_widget,
        diameter_widget,
        height_widget,
        whole_weight_widget,
        shucked_weight_widget,
        viscera_weight_widget,
        shell_weight_widget,
    ]
    form_grid = widgets.GridBox(
        children=fields,
        layout=widgets.Layout(
            grid_template_columns="repeat(2, minmax(280px, 1fr))",
            gap="12px 18px",
            width="100%",
        ),
    )

    def render_prediction_message(title: str, body: str, tone: str = "info") -> None:
        with result_output:
            clear_output()
            display(
                HTML(
                    f"""
                    <div class="nb-result nb-result-{tone}">
                      <h3>{title}</h3>
                      <p>{body}</p>
                    </div>
                    """
                )
            )

    def on_predict_clicked(_: widgets.Button) -> None:
        raw_values = {
            "sex": sex_widget.value,
            "length": str(length_widget.value),
            "diameter": str(diameter_widget.value),
            "height": str(height_widget.value),
            "whole_weight": str(whole_weight_widget.value),
            "shucked_weight": str(shucked_weight_widget.value),
            "viscera_weight": str(viscera_weight_widget.value),
            "shell_weight": str(shell_weight_widget.value),
        }
        cleaned_input, errors = validate_manual_input(raw_values)
        if errors:
            render_prediction_message(
                title="Entradas invalidas",
                body=" ".join(errors.values()),
                tone="error",
            )
            return

        try:
            prediction = predict_age(cleaned_input)
            render_prediction_message(
                title="Predicao concluida",
                body=f"Idade estimada: <strong>{prediction:.2f} anos</strong>.",
                tone="success",
            )
        except FileNotFoundError:
            render_prediction_message(
                title="Modelo nao encontrado",
                body="Treine os modelos antes de gerar previsoes manuais.",
                tone="error",
            )
        except Exception as exc:  # pragma: no cover - notebook fallback
            render_prediction_message(
                title="Falha na previsao",
                body=str(exc),
                tone="error",
            )

    predict_button.on_click(on_predict_clicked)
    render_prediction_message(
        title="Predicao manual",
        body="Preencha os campos e use o melhor modelo salvo para estimar a idade.",
    )

    intro = widgets.HTML(
        value="""
        <div class="nb-panel">
          <div class="nb-info-card">
            <h3>Previsao manual no notebook</h3>
            <p>Os campos abaixo reproduzem as features usadas no treinamento.</p>
          </div>
        </div>
        """
    )
    return widgets.VBox([intro, form_grid, predict_button, result_output])


def _build_training_tab(dataframe: pd.DataFrame) -> widgets.VBox:
    train_button = widgets.Button(description="Treinar modelos", icon="cogs")
    train_button.add_class("nb-action-button")
    output = widgets.Output()

    def render_training_payload(payload: Dict[str, object] | None = None) -> None:
        current_payload = payload or load_training_results()
        with output:
            clear_output()
            display(HTML(_build_training_html(current_payload)))

    def on_train_clicked(_: widgets.Button) -> None:
        with output:
            clear_output()
            display(
                HTML(
                    """
                    <div class="nb-result nb-result-info">
                      <h3>Treinamento em andamento</h3>
                      <p>O notebook esta treinando os modelos e atualizando os graficos.</p>
                    </div>
                    """
                )
            )

        try:
            payload = train_and_save_models(dataframe)
            render_training_payload(payload)
        except Exception as exc:  # pragma: no cover - notebook fallback
            with output:
                clear_output()
                display(
                    HTML(
                        f"""
                        <div class="nb-result nb-result-error">
                          <h3>Falha no treinamento</h3>
                          <p>{exc}</p>
                        </div>
                        """
                    )
                )

    train_button.on_click(on_train_clicked)
    render_training_payload()

    intro = widgets.HTML(
        value="""
        <div class="nb-panel">
          <div class="nb-info-card">
            <h3>Comparacao de modelos no notebook</h3>
            <p>Este painel treina Linear Regression, Decision Tree, Random Forest, KNN e SVR e salva o melhor pipeline.</p>
          </div>
        </div>
        """
    )
    return widgets.VBox([intro, train_button, output])


def launch_dashboard() -> widgets.Tab:
    _load_notebook_styles()

    dataframe = load_dataset()
    summary = get_dataset_summary(dataframe)

    overview_tab = widgets.VBox(
        [
            _render_card_grid(summary=summary, model_ready=BEST_MODEL_PATH.exists()),
            widgets.HTML(
                value="""
                <div class="nb-panel">
                  <div class="nb-info-card">
                    <h3>Como usar</h3>
                    <p>Navegue pelas abas para explorar os dados, visualizar a EDA, treinar os modelos e testar previsoes sem sair do Jupyter Notebook.</p>
                  </div>
                </div>
                """
            ),
        ]
    )
    data_tab = widgets.VBox([_render_dataset_tab(dataframe)])
    eda_tab = widgets.VBox([_render_eda_tab(dataframe)])
    training_tab = _build_training_tab(dataframe)
    prediction_tab = _build_prediction_tab()

    tabs = widgets.Tab(children=[overview_tab, data_tab, eda_tab, training_tab, prediction_tab])
    titles = ["Visao geral", "Dados", "EDA", "Modelagem", "Predicao"]
    for index, title in enumerate(titles):
        tabs.set_title(index, title)

    display(
        widgets.HTML(
            value="""
            <div class="nb-app-header">
              <p class="nb-eyebrow">Interface no notebook</p>
              <h1>Dashboard Abalone Regression</h1>
              <p>Backend modular em Python com interface interativa em ipywidgets.</p>
            </div>
            """
        )
    )
    display(tabs)
    return tabs
