# 🚗 ML_Vehicle_Detection_Pipeline

Pipeline completo de **detecção de objetos utilizando Deep Learning**, baseado em **YOLO (Ultralytics)** com técnicas avançadas de **data augmentation, otimização de hiperparâmetros e ensemble de bounding boxes**.

O projeto foi desenvolvido para experimentos de **Computer Vision**, permitindo treinar, validar e testar modelos de detecção em imagens ou vídeos.

---

# 📌 Visão Geral

Este notebook implementa um pipeline completo de detecção de objetos contendo:

- Treinamento com **YOLO (Ultralytics)**
- **Data Augmentation** com Albumentations
- Otimização de hiperparâmetros usando **Optuna**
- Rastreamento de experimentos com **Weights & Biases (WandB)**
- Fusão de detecções com **Weighted Boxes Fusion (WBF)**
- Inferência em imagens ou vídeos
- Visualização de resultados

O objetivo é fornecer um ambiente experimental robusto para desenvolvimento de modelos de **visão computacional para detecção de veículos ou objetos similares**.

---

# 🧠 Arquitetura do Pipeline

O fluxo do sistema segue as etapas abaixo:

## Pipeline

Dataset → Data Augmentation → Treinamento YOLO → Otimização (Optuna) → Monitoramento (WandB) → Ensemble (WBF) → Inferência

# 📂 Estrutura Esperada do Dataset

O dataset deve seguir o formato padrão **YOLO**:
```mermaid
flowchart TD
A[dataset] --> B[train]
A --> C[val]
A --> D[test]

B --> B1[images]
B --> B2[labels]

C --> C1[images]
C --> C2[labels]

D --> D1[images]
D --> D2[labels]

```

Valores **normalizados entre 0 e 1**.

---

# 📦 Bibliotecas Utilizadas

Principais bibliotecas do projeto:

| Biblioteca | Função |
|-------------|--------|
| ultralytics | Treinamento YOLO |
| albumentations | Data augmentation |
| optuna | Otimização de hiperparâmetros |
| wandb | Monitoramento de experimentos |
| ensemble-boxes | Weighted Boxes Fusion |
| roboflow | Integração de datasets |
| opencv | Processamento de imagens |
| matplotlib | Visualização |
| pandas / numpy | Manipulação de dados |

---

# ⚙️ Instalação

Execute no início do notebook:

```bash
pip install ultralytics albumentations roboflow optuna wandb ensemble-boxes
pip install numpy pandas matplotlib seaborn opencv-python
