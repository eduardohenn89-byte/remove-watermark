# Remove Watermark

Ferramenta desktop para remover marcas d'água de vídeos, com foco especial em vídeos gerados por inteligência artificial — como os produzidos pelo Sora, Kling, RunwayML, Pika, Hailuo, entre outros.

---

## Instalação

Você precisa do Python 3.10 ou superior instalado.

```bash
# Entre na pasta do projeto
cd "Remove Watermarker"

# Crie um ambiente virtual (recomendado)
python -m venv venv
venv\Scripts\activate

# Instale as dependências
pip install -r requirements.txt
```

---

## Como usar

```bash
python main.py
```

Ao abrir o app, siga estes passos:

1. **Abra o vídeo** — clique em "Selecionar Video" e escolha o arquivo. Formatos aceitos: MP4, MOV, AVI, MKV, WebM.
2. **Marque a area da marca d'agua** — escolha um dos dois modos no painel lateral:
   - **Lapís / Pincel**: pinte diretamente sobre a marca d'água no preview. Ajuste o tamanho do pincel conforme necessário. Você pode usar o player para navegar entre frames e garantir que a marcação cobre bem a area.
   - **Automatico**: o app analisa o frame e tenta detectar a regiao automaticamente. Util para marcas d'água com alto contraste ou semitransparência. Revise o resultado antes de processar.
3. **Processe o video** — clique em "Remover Marca D'água". Acompanhe o progresso na barra inferior.
4. **Compare o resultado** — após o processamento, use o botao "Ver: Original" para alternar entre o video original e o processado.
5. **Exporte** — quando estiver satisfeito, clique em "Exportar MP4" e escolha onde salvar.

---

## Configuracoes

| Opcao               | Descricao                                                |
| ------------------- | -------------------------------------------------------- |
| Tamanho do pincel   | Define a espessura do traço na marcacao manual           |
| Expansao da mascara | Dilata a area marcada para cobrir as bordas da marca     |
| Motor OpenCV        | Rapido, funciona sem GPU. Bom para a maioria dos casos   |
| Motor ProPainter    | Resultado de maior qualidade, requer GPU NVIDIA com CUDA |
| Raio de inpainting  | Controla o alcance do algoritmo OpenCV                   |

---

## ProPainter (opcional)

O ProPainter e um motor de inpainting avancado baseado em deep learning. Para usa-lo, e necessario uma GPU NVIDIA com CUDA e seguir os passos abaixo:

```bash
git clone https://github.com/sczhou/ProPainter propainter
cd propainter
pip install -r requirements.txt
```

Apos a instalacao, o motor aparecera habilitado no painel de configuracoes do app.

---

## Estrutura do projeto

```
Remove Watermarker/
├── main.py
├── requirements.txt
├── README.md
└── app/
    ├── gui/
    │   ├── main_window.py      Janela principal
    │   ├── canvas_panel.py     Preview, player e pincel interativo
    │   └── settings_panel.py   Painel de configuracoes
    ├── core/
    │   ├── detector.py         Geracao de mascara (manual e automatica)
    │   ├── inpainter.py        Backends de inpainting
    │   ├── pipeline.py         Processamento frame a frame
    │   └── exporter.py         Exportacao em MP4
    └── utils/
        ├── video_utils.py
        └── mask_utils.py
```

---

## Observacao

Esta ferramenta e destinada a uso pessoal. Respeite os termos de uso dos conteudos que voce processar.
