# PP02 — Diagnóstico de Doenças Foliares com Redes Convolucionais

**Autores identificados no projeto:** Felipe Rodrigues de Oliveira e Davi Ramalho Castro Pinheiro  
**Professor responsável:** Prof. Alan Rocha  
**Atividade/componente:** PP02  
**Instituição:** não identificada nos arquivos do projeto recebidos.

Este repositório contém o notebook dos Experimentos 1 a 4 e os artefatos de resultados. **A execução oficial é feita no Google Colab**, pelo notebook `notebooks/PP02_Exp1_a_Exp4_corrigido.ipynb`.

## 1. Objetivo e experimentos

O projeto investiga a classificação de doenças foliares usando a versão colorida da PlantVillage (38 classes) e compara arquiteturas convolucionais clássicas com a arquitetura própria FolhaNet.

| Experimento | Modelos | Inicialização |
|---|---|---|
| 1 | ResNet-18, InceptionV3 e VGG-16 (BN) | Treinamento do zero |
| 2 | ResNet-18, InceptionV3 e VGG-16 (BN) | Pesos pré-treinados no ImageNet-1k e ajuste fino |
| 3 | FolhaNet | Treinamento do zero |
| 4 | FolhaNet | Pré-treinamento na Tiny ImageNet e ajuste fino na PlantVillage |

A partição principal é estratificada por classe, com 70% para treino, 15% para validação e 15% para teste, usando semente 42. A mesma partição deve ser usada em todos os experimentos.

## 2. Identificação dos resultados principais

A tabela abaixo compara os modelos treinados do zero: Experimento 1 (arquiteturas clássicas) e Experimento 3 (FolhaNet). Os valores foram transcritos dos artefatos `media_por_rede_saida_original_historico.csv`, `custo_modelos_historico.csv` e `parametros_modelos_historico.csv`.

| Experimento | Modelo | Sementes | F1 macro no teste | Parâmetros |
|---|---|---:|---:|---:|
| 1 | ResNet-18 | 3 | 0,9963 ± 0,0005 | 11,20 M |
| 1 | InceptionV3 | 1 | 0,9971 | 24,45 M |
| 1 | VGG-16 (BN) | 1 | 0,9950 | 134,42 M |
| 3 | **FolhaNet** | **3** | **0,9963 ± 0,0003** | **1,84 M** |

**Interpretação:** a FolhaNet alcançou F1 macro média de teste igual à média da ResNet-18 e superior à da VGG-16 (BN), ficando 0,0008 abaixo da InceptionV3, que foi avaliada com uma única semente. A FolhaNet tem 1,84 milhão de parâmetros: aproximadamente 6,1 vezes menos que a ResNet-18, 13,3 vezes menos que a InceptionV3 e 73 vezes menos que a VGG-16 (BN). Portanto, o resultado de destaque é a competitividade da FolhaNet com uma quantidade substancialmente menor de parâmetros — não uma superioridade de F1 sobre todas as arquiteturas clássicas.

Os números são os resultados registrados nos CSVs históricos incluídos no pacote; pequenas diferenças podem ocorrer em novas execuções devido a hardware, versões de bibliotecas e não determinismo de operações em GPU. A quantidade de sementes não é igual para todas as arquiteturas, então a comparação deve ser interpretada com essa ressalva.

## 3. Estrutura do repositório

Mantenha os nomes das pastas exatamente como abaixo, inclusive as letras maiúsculas, pois o Colab utiliza Linux e diferencia maiúsculas de minúsculas. As pastas `checkpoints/` e `predicao/` e os demais artefatos necessários à reprodução devem ser obtidos pelo Google Drive indicado na Seção 5.

```text
PP02/
├── Figuras/           # figuras PNG dos experimentos
├── historico/         # históricos de treinamento por época (CSV)
├── notebooks/        # notebook principal
│   └── PP02_Exp1_a_Exp4_corrigido.ipynb
├── particao/          # partição individual das imagens
│   └── particao.csv
├── Tabelas/           # tabelas CSV dos experimentos
├── checkpoints/       # checkpoints e metadados baixados do Google Drive
├── predicao/          # caches de probabilidades/predições, quando disponíveis
├── .gitattributes
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

O notebook foi ajustado para ler e gravar diretamente nesses diretórios. Não é necessário renomear pastas nem editar células manualmente. Os checkpoints não devem ser versionados no Git; devem ser baixados do Google Drive conforme as instruções da Seção 6.

## 4. Ambiente e dependências

- **Ambiente oficial:** Google Colab.
- **Acelerador:** selecione GPU para a execução integral. Sem GPU, o treinamento pode ficar muito lento.
- O Colab fornece PyTorch e TorchVision. O `requirements.txt` lista as dependências adicionais do projeto e não fixa versões de PyTorch/TorchVision, evitando substituir as versões compatíveis com CUDA do runtime.
- A primeira seção do notebook instala `torchinfo` automaticamente.

Se alguma dependência adicional estiver ausente, execute no Colab, após montar o Drive:

```python
%pip install -r "/content/drive/MyDrive/PP02/requirements.txt"
```

## 5. Obtenção das bases de dados e dos arquivos do projeto

**Antes de executar o notebook, acesse o link do Google Drive abaixo e baixe os arquivos e pastas disponibilizados para o projeto.** Esses arquivos incluem os artefatos necessários para reproduzir os resultados já obtidos, especialmente os checkpoints, a partição utilizada e os arquivos de resultados.

**Google Drive — arquivos do projeto PP02:**  
<https://drive.google.com/drive/folders/1VDCZ-NDHQ-OxkRKrTeUFomblnAUszlJb?usp=sharing>

Após o download, extraia os arquivos, quando necessário, e copie as pastas para `Meu Drive/PP02/`, preservando os nomes e a estrutura de diretórios apresentados na Seção 3. **Não execute o notebook antes de baixar e organizar os arquivos do Drive**, pois a ausência dos checkpoints ou da partição original pode impedir a reprodução dos resultados sem retreinamento.

### PlantVillage

A base PlantVillage também pode ser obtida diretamente da fonte indicada abaixo. O notebook utiliza sua versão colorida, com 38 classes.

- Repositório: <https://github.com/spMohanty/PlantVillage-Dataset>
- Diretório usado: `PlantVillage-Dataset/raw/color/` (versão colorida).
- Destino temporário no Colab: `/content/PlantVillage-Dataset/raw/color/`.

### Tiny ImageNet

Usada no pré-treinamento da FolhaNet no Experimento 4.

- Download oficial: <https://cs231n.stanford.edu/tiny-imagenet-200.zip>
- Diretório temporário no Colab: `/content/tiny-imagenet-200/`.

As bases de dados são armazenadas temporariamente no ambiente do Colab e poderão precisar ser baixadas novamente em outra sessão. Os arquivos de resultados e checkpoints, por sua vez, devem ser mantidos no Google Drive para que possam ser reutilizados.

## 6. Checkpoints: obtenção e uso sem retreinamento

Os pesos treinados e estados de retomada ficam em `checkpoints/` e **não devem ser versionados no Git**. Eles estão disponibilizados na pasta compartilhada do Google Drive do projeto:

**Link para baixar os checkpoints e os demais arquivos:**  
<https://drive.google.com/drive/folders/1VDCZ-NDHQ-OxkRKrTeUFomblnAUszlJb?usp=sharing>

Para reproduzir as tabelas e figuras sem retreinar as redes:

1. Acesse o link do Google Drive indicado acima.
2. Baixe os arquivos e pastas disponibilizados. É necessário baixar a pasta `checkpoints/` completa, preservando sua estrutura interna.
3. Copie a pasta `checkpoints/` para `Meu Drive/PP02/checkpoints/`.
4. Mantenha os arquivos de metadados, incluindo `config.json`, `concluido.json` e os estados de cada execução.
5. Verifique também se os arquivos do pré-treinamento da FolhaNet, utilizados no Experimento 4, estão presentes.

**Importante:** não basta baixar somente o notebook. Para reproduzir os resultados registrados sem retreinar as redes, é indispensável baixar os checkpoints e seus metadados no link do Google Drive e colocá-los nos caminhos esperados pelo notebook. Baixe também os demais artefatos disponibilizados no Drive, como a partição original, os históricos, as tabelas, as figuras e os caches de predição, quando presentes.

Os pesos oficiais do ImageNet fornecidos pelo TorchVision não substituem os checkpoints específicos das execuções deste projeto nem os pesos do pré-treinamento da FolhaNet na Tiny ImageNet. Se os checkpoints personalizados estiverem ausentes ou incompatíveis com a configuração atual, o notebook poderá treinar novamente as redes correspondentes.

## 7. Partição dos dados

O arquivo `particao/particao.csv` contém a alocação individual das imagens e deve ter as colunas:

```text
arquivo,classe,conjunto
```

A coluna `conjunto` identifica `treino`, `val` ou `teste`. **Mantenha e versione exatamente o CSV utilizado nos experimentos reportados.** Não substitua esse arquivo por `resumo_particao_historico.csv`: este último contém somente as quantidades por subconjunto e não identifica a alocação de cada imagem.

O arquivo original `particao/particao.csv` deve ser baixado do Google Drive do projeto, junto com os demais artefatos. Se o arquivo não existir, a célula 2.1 do notebook gera um novo arquivo com a semente 42 e o salva no diretório correto. Para reproduzir os resultados já registrados, use o CSV original, não uma partição recém-gerada sem verificar a correspondência com os checkpoints.

## 8. Sementes e configurações principais

| Etapa | Sementes |
|---|---|
| Partição treino/validação/teste | 42 |
| Experimentos 1 e 2 — ResNet-18 | 42, 43 e 44 |
| Experimentos 1 e 2 — InceptionV3 e VGG-16 (BN) | 42 |
| Experimentos 3 e 4 — FolhaNet | 42, 43 e 44 |
| Pré-treinamento da FolhaNet na Tiny ImageNet | 42 |

A configuração oficial é `MODO_RAPIDO = False` e `FRACAO_TREINO = 1.0`. Não altere sementes, hiperparâmetros, partição ou parâmetros do modelo ao tentar reaproveitar checkpoints: essas alterações podem invalidar a assinatura de uma execução e iniciar novo treinamento.

## 9. Execução no Google Colab

1. Baixe os arquivos do Google Drive indicado na Seção 5 e coloque a pasta `PP02` diretamente em **Meu Drive**, preservando a estrutura de diretórios.
2. Confira se o notebook está em `Meu Drive/PP02/notebooks/PP02_Exp1_a_Exp4_corrigido.ipynb`.
3. Abra <https://colab.research.google.com/> e use **Arquivo → Abrir notebook → Google Drive** para abrir o notebook.
4. No Colab, selecione **Ambiente de execução → Alterar o tipo de ambiente de execução → GPU**.
5. Execute as células em ordem, do início ao fim, usando **Ambiente de execução → Executar tudo** (`Ctrl+F9`) e autorize o acesso ao Google Drive quando solicitado.

O notebook já monta o Drive e grava os arquivos nos diretórios `checkpoints/`, `Figuras/`, `historico/`, `particao/`, `predicao/` e `Tabelas/`. Nenhuma edição manual nas células 0.4 ou 2.1 é necessária, desde que os arquivos originais tenham sido baixados e estejam nos caminhos esperados.

`MODO_RAPIDO = True` serve apenas para depuração, com menos dados e épocas; não reproduz os resultados oficiais. Para execução oficial, mantenha `MODO_RAPIDO = False`.

Se o Colab interromper a sessão, reconecte e execute o notebook novamente. A retomada depende da presença dos checkpoints e metadados no Drive e da correspondência entre suas configurações e as do notebook.

## 10. Arquivos de resultados e reprodução

- `Figuras/`: figuras PNG dos experimentos.
- `Tabelas/`: tabelas CSV, incluindo métricas por execução/rede, análises por classe, custo computacional e comparações estatísticas.
- `historico/`: métricas por época para cada treinamento.
- `particao/particao.csv`: partição completa por imagem.
- `checkpoints/`: pesos e metadados necessários para inferência e retomada sem retreinar.
- `predicao/`: caches de probabilidades/predições, quando disponíveis.

Para reproduzir os resultados sem retreinamento, baixe do Google Drive os arquivos e pastas do projeto e mantenha juntos: o notebook desta versão, `particao/particao.csv`, os checkpoints e respectivos metadados, os históricos e os caches de predição existentes. Utilize também as tabelas e figuras já disponibilizadas para consultar os resultados registrados. Não misture arquivos de execuções ou versões diferentes do notebook.

## 11. Licença

Consulte o arquivo `LICENSE` incluído na raiz do repositório.
