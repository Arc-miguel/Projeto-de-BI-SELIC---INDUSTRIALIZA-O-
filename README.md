# Selic & Industrialização no Brasil — Projeto de BI e Analytics (Fase 2)

**Estudante:** Miguel Dornelles Cabral  
**Instituição:** Pontifícia Universidade Católica do Rio Grande do Sul (PUCRS Online)  
**Disciplina:** Projeto em Business Intelligence e Analytics (Baseado na Aula 10)  

## 1. Visão Geral do Projeto
Implementação completa de **Business Intelligence e Analytics** para investigar condições macroeconômicas que permitam reduzir a taxa básica de juros (**Selic**) sem romper o teto da meta de inflação (**IPCA ≤ 4,50%**), estimulando o investimento produtivo (**FBCF** e **Crédito PJ**) e a atividade industrial brasileira.

## 2. KPIs Estratégicos Alinhados
| KPI | Fórmula / Definição | Fonte | Meta / Referência |
| :--- | :--- | :--- | :--- |
| **Taxa Selic Meta (% a.a.)** | Taxa básica definida pelo COPOM no fechamento do trimestre | BACEN (SGS 432) | 15,00% a.a. em 2025-T4 |
| **Juro Real Ex-Post (% a.a.)** | $[(1 + \text{Selic}) / (1 + \text{IPCA}) - 1] \times 100$ | Calculado (ETL/DW) | Faixa neutra: 3,5% a 6,5% a.a. |
| **IPCA Acumulado 12m (%)** | Variação oficial acumulada em 12 meses ao consumidor | IBGE (SIDRA 1737) | Meta CMN: 3,00% (Teto: 4,50%) |
| **Hiato da Capacidade (NUCI)** | $\text{NUCI observado} - 82,0\%$ | IPEA / FGV | $< 0$ p.p. indica folga fabril |
| **PIB Industrial & PIM-PF (%)** | Variação real anual (YoY) da indústria e produção física | IBGE (SCN / PIM-PF) | Expansão sustentada $> 2,0\%$ a.a. |
| **FBCF & Crédito PJ (YoY %)** | Formação Bruta de Capital Fixo e concessões de crédito PJ | IBGE / BACEN SGS | Expansão do investimento fixo |
| **Janela de Oportunidade** | $\text{Juro Real} > 4,5\% \land \text{IPCA} \le 4,50\% \land \text{NUCI} < 81,5\%$ | KPI Prescritivo (DW) | 7 trimestres (8,0% da série) |

## 3. Como Executar no Google Colab
1. Abra `notebooks/Projeto_BI_Analytics_Fase2_Aula10_Colab.ipynb` no Google Colab;
2. Instale as dependências (`pip install -r requirements.txt`);
3. Execute as células sequencialmente para gerar o Data Warehouse, treinar os modelos `LinearRegression` (`scikit-learn`) e reproduzir os gráficos e simulações.
