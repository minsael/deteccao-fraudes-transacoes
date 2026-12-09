# deteccao-fraudes-transacoes
Projeto de detecção de anomalias em transações financeiras utilizando Python e Machine Learning
Detecção de Fraudes em Transações Financeiras
Projeto de estudo desenvolvido durante um curso de Machine Learning, com o objetivo de explorar modelos de classificação para identificar transações financeiras fraudulentas em uma base de dados desbalanceada.
Contexto: este repositório registra a reprodução do notebook apresentado pela professora durante o curso. O código foi acompanhado e reproduzido para fins de aprendizado, sem alterações autorais em relação à implementação da aula.

Objetivo
Investigar como modelos de Machine Learning podem diferenciar transações legítimas de transações fraudulentas e observar como o desbalanceamento das classes afeta o treinamento e, principalmente, a avaliação dos resultados.

O notebook utiliza a coluna Class como variável-alvo:
- 0: transação legítima;
- 1: transação fraudulenta.
Base de dados e desbalanceamento
A base é carregada diretamente do endereço utilizado no notebook:

creditcard.csv — arquivo hospedado no Google Cloud Storage

A distribuição das classes observada no notebook foi:
Classe	Proporção
Transações legítimas (0)	99,8273%
Transações fraudulentas (1)	0,1727%


Esse desbalanceamento significa que há muito mais exemplos de transações legítimas do que de fraudes. Nesse cenário, a acurácia isolada pode dar uma impressão enganosa do desempenho: um modelo pode acertar quase todas as transações simplesmente favorecendo a classe majoritária e, ainda assim, deixar de identificar muitas fraudes.

Por isso, a análise dá atenção especial às métricas da classe 1 (fraude):
- Precisão (precision): entre as transações sinalizadas como fraude, quantas realmente eram fraudes.
- Recall: entre todas as fraudes existentes no conjunto de teste, quantas foram identificadas pelo modelo.
- F1-score: média harmônica entre precisão e recall, útil para observar o equilíbrio entre as duas métricas.
Preparação dos dados
As etapas presentes no notebook foram:
1. Carregamento da base com pandas e visualização inicial dos registros.
2. Análise da proporção entre as classes com value_counts(normalize=True).
3. Criação da variável Amount_log, aplicando numpy.log1p à coluna Amount.
4. Padronização da coluna Amount com StandardScaler, criando a variável Amount.scaled.
5. Separação entre as variáveis preditoras (X) e a variável-alvo (y).
6. Divisão em conjuntos de treino e teste com proporção de 70% para treino e 30% para teste, utilizando stratify=y e random_state=42 para preservar a proporção das classes.
O notebook também demonstra duas abordagens para lidar com o desbalanceamento:
- Undersampling: seleção de uma quantidade de exemplos da classe majoritária igual à quantidade de fraudes.
- SMOTE: geração de exemplos sintéticos da classe minoritária.
Observação importante: embora essas duas abordagens sejam calculadas no notebook (df_under e X_smote/`y_smote`), os modelos avaliados nos relatórios apresentados a seguir são treinados com X_train e y_train da divisão original. Portanto, os resultados da tabela não devem ser interpretados como resultados de modelos treinados após undersampling ou SMOTE.

Outra particularidade da implementação é que o StandardScaler usado para criar Amount.scaled é ajustado antes da divisão entre treino e teste. Em uma versão futura, esse ajuste pode ser feito somente com os dados de treino, para evitar que informações do conjunto de teste participem da preparação.
Modelos e comparação dos resultados
O notebook apresenta relatórios de classificação para Regressão Logística, Random Forest e XGBoost. Também avalia a Regressão Logística com um limiar de decisão personalizado de 0.30.

Os valores abaixo correspondem à classe 1 (fraude), conforme os relatórios gerados no notebook. Os resultados estão arredondados para duas casas decimais.
Modelo / configuração	Precisão	Recall	F1-score
Regressão Logística (limiar padrão)	0,87	0,66	0,75
Regressão Logística (threshold = 0,30)	0,85	0,71	0,77
Random Forest	0,84	0,76	0,79
XGBoost	0,94	0,78	0,85


Com base nos relatórios apresentados, o XGBoost obteve o melhor resultado geral entre os modelos comparados para a classe de fraude, com precisão de 0,94, recall de 0,78 e F1-score de 0,85.

A Regressão Logística também foi avaliada por meio da curva ROC, apresentando AUC de aproximadamente 0,9297. O notebook ainda gera a curva Precision-Recall, mas não registra um valor numérico de área sob essa curva.
Configurações adicionais presentes no notebook
- Random Forest: 50 árvores (n_estimators=50), profundidade máxima 10 (max_depth=10) e class_weight="balanced".
- XGBoost: configuração scale_pos_weight=10 e métrica de avaliação logloss.
- GridSearchCV: busca de hiperparâmetros para XGBoost com validação cruzada de 3 partes (cv=3), avaliando max_depth entre 3 e 5 e n_estimators entre 50 e 100. A busca retornou max_depth=5 e n_estimators=100, utilizando recall como critério (scoring="recall").
A busca de hiperparâmetros apresenta os melhores parâmetros encontrados, mas o notebook não gera um relatório de classificação separado para o melhor estimador dessa busca. Por isso, esses parâmetros não são apresentados como uma nova linha na tabela de comparação.

O notebook também constrói um Pipeline com StandardScaler e LogisticRegression, mas não apresenta um relatório de métricas específico para essa etapa.

Na execução registrada, a Regressão Logística também emitiu um aviso de convergência ao atingir o limite de 1.000 iterações. Os valores da tabela reproduzem os relatórios que aparecem no notebook; esse aviso é um ponto que pode ser investigado em uma revisão futura.
Escolha do limiar de decisão (threshold)
Na etapa de ajuste do limiar, foi utilizado o valor 0,30 sobre as probabilidades previstas pela Regressão Logística.

A comparação com a predição padrão da Regressão Logística foi:
Métrica da classe de fraude	Limiar padrão	Threshold = 0,30
Precisão	0,87	0,85
Recall	0,66	0,71
F1-score	0,75	0,77


Com o threshold de 0,30, o recall aumentou de 0,66 para 0,71, enquanto a precisão caiu de 0,87 para 0,85. Isso ilustra a relação entre as métricas: reduzir o limiar pode fazer o modelo sinalizar mais transações como suspeitas, aumentando a identificação de fraudes, mas também pode elevar a quantidade de transações legítimas classificadas incorretamente.

O valor 0.30 foi definido diretamente no notebook. Não há nele uma busca automatizada pelo melhor threshold.
Interpretabilidade com SHAP
O notebook utiliza SHAP para analisar as previsões do modelo XGBoost. A explicação é calculada para as primeiras 100 observações do conjunto de teste (X_test[:100]) e apresentada em um gráfico de importância média absoluta dos valores SHAP.

Entre as variáveis destacadas no gráfico, as que aparecem com maior importância são:
1. V4;
2. V14;
3. V12;
4. V10;
5. V3;
6. Time;
7. V26;
8. V16;
9. V11.
V4 e V14 aparecem como as variáveis de maior importância média no gráfico. Essa visualização ajuda a entender quais características mais influenciaram as previsões do modelo analisado.

A análise apresentada é de importância global baseada na magnitude média absoluta dos valores SHAP. Portanto, o gráfico indica a intensidade da influência das variáveis, mas não demonstra, por si só, se valores maiores ou menores de cada variável aumentam a probabilidade de fraude. Além disso, como os nomes V1, V2 etc. são identificadores presentes na própria base, o notebook não fornece uma interpretação de negócio específica para cada uma delas.
Relação com a implementação apresentada no curso
O notebook foi reproduzido a partir da implementação apresentada pela professora, sem modificações autorais no código, nos modelos ou nos parâmetros. As etapas e os resultados documentados neste README correspondem ao conteúdo e às saídas registradas no notebook.

Este repositório tem, portanto, finalidade educacional: manter o material desenvolvido durante o curso, registrar os conceitos praticados e servir como referência para estudos e projetos futuros.
Como executar
O notebook pode ser aberto no Google Colab.
1. Acesse o arquivo deteccao_fraudes.ipynb no repositório.
2. Abra ou faça o download do notebook.
3. No Google Colab, utilize Arquivo → Fazer upload de notebook.
4. Execute as células em ordem.
A primeira etapa do notebook carrega a base de dados por meio de uma URL, então é necessário ter conexão com a internet.

As principais bibliotecas utilizadas são pandas, numpy, scikit-learn, matplotlib, imbalanced-learn, xgboost e shap.
Projeto desenvolvido para fins de estudo e aprendizado em Machine Learning.
