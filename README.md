# 🏃 Dashboard de Treino GPX

Aplicação web interativa para visualização e análise de dados de treinos a partir de arquivos GPX.

## 📋 Funcionalidades

- **Upload de arquivos GPX**: Interface simples para carregar arquivos de treino
- **Estatísticas detalhadas**: 
  - Duração, distância total
  - Velocidade média e máxima
  - Pace médio
  - Frequência cardíaca (se disponível)
  - Ganho/perda de elevação
- **Mapa interativo**: Visualização da rota com marcadores de início e fim
- **Gráficos analíticos**:
  - Velocidade ao longo da distância
  - Perfil de elevação
  - Frequência cardíaca
  - Pace
  - Cadência (se disponível)

## 🚀 Instalação

1. Clone ou baixe este repositório

2. Instale as dependências:
```bash
pip install -r requirements.txt
```

## 💻 Como usar

1. Execute a aplicação:
```bash
streamlit run app.py
```

2. A aplicação abrirá automaticamente no navegador (geralmente em `http://localhost:8501`)

3. No menu lateral, faça upload de um arquivo GPX

4. O dashboard será gerado automaticamente com todas as visualizações

## 📦 Dependências

- `streamlit`: Framework web para a interface
- `pandas`: Manipulação de dados
- `numpy`: Cálculos numéricos
- `plotly`: Gráficos interativos
- `folium`: Mapas interativos
- `streamlit-folium`: Integração Folium com Streamlit

## 📝 Formato do arquivo GPX

O aplicativo suporta arquivos GPX padrão com extensões Garmin para:
- Frequência cardíaca (heart rate)
- Velocidade (speed)
- Cadência (cadence)

## 🎯 Exemplo de uso

```bash
# Instalar dependências
pip install -r requirements.txt

# Executar aplicação
streamlit run app.py
```

## 📄 Licença

Este projeto é de código aberto e está disponível para uso livre.
