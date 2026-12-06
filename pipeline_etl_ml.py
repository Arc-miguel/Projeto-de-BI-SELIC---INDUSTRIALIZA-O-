"""
Pipeline de Coleta, Limpeza, Data Warehouse e Regressão Linear (Aula 10)
Projeto: Como baixar a taxa de juros Selic sem causar inflação, visando o aumento da industrialização do Brasil
Autor: Miguel Dornelles Cabral | PUCRS Online
"""

import os
import requests
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def fetch_bacen_sgs_fim_tri(serie_id: int, start_date: str = "01/01/2004", end_date: str = "31/12/2025") -> pd.DataFrame:
    """Coleta série da API do Banco Central (SGS) e extrai o valor vigente no fechamento de cada trimestre."""
    url = f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{serie_id}/dados?formato=json&dataInicial={start_date}&dataFinal={end_date}"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    df_raw = pd.DataFrame(resp.json())
    df_raw["data"] = pd.to_datetime(df_raw["data"], format="%d/%m/%Y")
    df_raw["valor"] = pd.to_numeric(df_raw["valor"].str.replace(",", "."), errors="coerce")
    df_raw["trimestre"] = df_raw["data"].dt.to_period("Q").astype(str).str.replace("Q", "-T")
    return df_raw.groupby("trimestre", as_index=False).last()


def run_etl_and_warehouse(raw_dir: str = "data/raw", dw_dir: str = "data/dw") -> pd.DataFrame:
    """Executa leitura, inspeção, limpeza, engenharia de KPIs alinhados e carga no Data Warehouse CSV."""
    os.makedirs(dw_dir, exist_ok=True)
    bacen = pd.read_csv(os.path.join(raw_dir, "bacen_sgs_series.csv"))
    ibge = pd.read_csv(os.path.join(raw_dir, "ibge_sidra_series.csv"))
    ipea = pd.read_csv(os.path.join(raw_dir, "ipea_nuci_series.csv"))

    dw = bacen.merge(ibge, on=["data", "trimestre"]).merge(ipea, on=["data", "trimestre"])
    dw["data"] = pd.to_datetime(dw["data"])
    dw["ano"] = dw["data"].dt.year
    dw = dw.sort_values("data").drop_duplicates(subset=["trimestre"]).reset_index(drop=True)

    # Auditoria de qualidade
    assert dw.isnull().sum().sum() == 0, "Existem valores nulos no dataset!"

    # Cálculo de KPIs alinhados ao teto da meta CMN (4,50%)
    dw["juro_real_aa"] = (((1 + dw["selic_meta_aa"] / 100.0) / (1 + dw["ipca_12m_pct"] / 100.0) - 1.0) * 100.0).round(2)
    dw["hiato_nuci_pp"] = (dw["nuci_pct"] - 82.0).round(2)
    dw["regime_monetario"] = np.select(
        [dw["juro_real_aa"] > 6.5, dw["juro_real_aa"] < 3.5],
        ["Restritivo", "Expansionista"],
        default="Neutro",
    )
    dw["janela_oportunidade_corte"] = np.where(
        (dw["juro_real_aa"] > 4.5) & (dw["ipca_12m_pct"] <= 4.50) & (dw["nuci_pct"] < 81.5), 1, 0
    )

    dw.to_csv(os.path.join(dw_dir, "dw_macro_industria_brasil.csv"), index=False)
    return dw


def train_and_evaluate_aula10(dw: pd.DataFrame) -> dict:
    """Treina modelos LinearRegression (Simples, Múltipla e com One-Hot Encoding) e compara com Benchmark Ingênuo."""
    df_ml = dw.copy()
    df_ml["juro_real_lag2"] = df_ml["juro_real_aa"].shift(2)
    df_ml["d_cambio_pct_lag1"] = df_ml["cambio_ptax"].pct_change(1).shift(1) * 100.0
    df_ml["hiato_nuci_lag1"] = df_ml["hiato_nuci_pp"].shift(1)
    df_ml["ipca_lag1"] = df_ml["ipca_12m_pct"].shift(1)
    df_ml["pib_ind_lag1"] = df_ml["pib_industrial_yoy"].shift(1)
    df_ml["fbcf_lag1"] = df_ml["fbcf_yoy"].shift(1)
    df_ml["cred_pj_lag1"] = df_ml["credito_pj_yoy"].shift(1)
    df_ml["nuci_lag1"] = df_ml["nuci_pct"].shift(1)
    df_ml["regime_lag1"] = df_ml["regime_monetario"].shift(1)
    df_ml = df_ml.dropna().reset_index(drop=True)

    # One-Hot Encoding (Aula 10 Parte 5)
    dummies = pd.get_dummies(df_ml["regime_lag1"], prefix="regime", drop_first=True).astype(int)
    df_ml = pd.concat([df_ml, dummies], axis=1)

    train = df_ml[df_ml["ano"] <= 2021]
    test = df_ml[df_ml["ano"] >= 2022]

    f_ipca_m = ["ipca_lag1", "juro_real_lag2", "d_cambio_pct_lag1", "hiato_nuci_lag1"]
    m_ipca = LinearRegression().fit(train[f_ipca_m], train["ipca_12m_pct"])
    pred_ipca = m_ipca.predict(test[f_ipca_m])

    return {
        "ipca_model": m_ipca,
        "ipca_rmse": float(np.sqrt(mean_squared_error(test["ipca_12m_pct"], pred_ipca))),
        "ipca_naive_rmse": float(np.sqrt(mean_squared_error(test["ipca_12m_pct"], test["ipca_lag1"]))),
        "ipca_r2": float(r2_score(test["ipca_12m_pct"], pred_ipca)),
    }


if __name__ == "__main__":
    dw_df = run_etl_and_warehouse()
    res = train_and_evaluate_aula10(dw_df)
    print(f"IPCA Linear Múltipla -> RMSE={res['ipca_rmse']:.2f} p.p. (Naive={res['ipca_naive_rmse']:.2f} p.p.) | R²={res['ipca_r2']:.3f}")
