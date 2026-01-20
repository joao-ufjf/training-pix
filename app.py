import streamlit as st
import pandas as pd
import numpy as np
import xml.etree.ElementTree as ET
import plotly.graph_objects as go
import plotly.express as px
from streamlit_folium import st_folium
import folium
from folium import plugins
import tempfile
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuração da página
st.set_page_config(
    page_title="Dashboard de Treino GPX",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS customizado
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)


def parse_gpx_file(file_path):
    """
    Parse um arquivo GPX e retorna um DataFrame com os dados do treino.
    """
    try:
        # Parse XML diretamente para extrair extensões
        tree = ET.parse(file_path)
        root = tree.getroot()
        
        # Namespaces
        ns = {
            'gpx': 'http://www.topografix.com/GPX/1/1',
            'ns3': 'http://www.garmin.com/xmlschemas/TrackPointExtension/v1'
        }
        
        data = []
        
        # Encontrar todos os track points
        for trkpt in root.findall('.//gpx:trkpt', ns):
            lat = float(trkpt.get('lat'))
            lon = float(trkpt.get('lon'))
            
            # Extrair elevação
            ele_elem = trkpt.find('gpx:ele', ns)
            elevation = float(ele_elem.text) if ele_elem is not None and ele_elem.text else None
            
            # Extrair tempo
            time_elem = trkpt.find('gpx:time', ns)
            time = pd.to_datetime(time_elem.text) if time_elem is not None and time_elem.text else None
            
            row = {
                'latitude': lat,
                'longitude': lon,
                'elevation': elevation,
                'time': time
            }
            
            # Extrair extensões (heart rate, speed, cadence)
            extensions = trkpt.find('gpx:extensions', ns)
            if extensions is not None:
                tpe = extensions.find('ns3:TrackPointExtension', ns)
                if tpe is not None:
                    hr_elem = tpe.find('ns3:hr', ns)
                    if hr_elem is not None and hr_elem.text:
                        row['heart_rate'] = int(hr_elem.text)
                    
                    speed_elem = tpe.find('ns3:speed', ns)
                    if speed_elem is not None and speed_elem.text:
                        row['speed'] = float(speed_elem.text) * 3.6  # Converter m/s para km/h
                    
                    cad_elem = tpe.find('ns3:cad', ns)
                    if cad_elem is not None and cad_elem.text:
                        row['cadence'] = int(cad_elem.text)
            
            data.append(row)
        
        df = pd.DataFrame(data)
        
        # Processar dados
        if not df.empty:
            df['time'] = pd.to_datetime(df['time'])
            df = df.sort_values('time').reset_index(drop=True)
            
            # Calcular distância entre pontos (Haversine)
            def haversine_distance(lat1, lon1, lat2, lon2):
                R = 6371000  # Raio da Terra em metros
                phi1 = np.radians(lat1)
                phi2 = np.radians(lat2)
                delta_phi = np.radians(lat2 - lat1)
                delta_lambda = np.radians(lon2 - lon1)
                
                a = np.sin(delta_phi/2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda/2)**2
                c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
                
                return R * c
            
            # Calcular distância acumulada
            distances = [0]
            for i in range(1, len(df)):
                dist = haversine_distance(
                    df.iloc[i-1]['latitude'], df.iloc[i-1]['longitude'],
                    df.iloc[i]['latitude'], df.iloc[i]['longitude']
                )
                distances.append(dist)
            
            df['distance'] = distances
            df['distance_accumulated'] = df['distance'].cumsum() / 1000  # em km
            
            # Calcular tempo decorrido
            df['time_elapsed'] = (df['time'] - df['time'].iloc[0]).dt.total_seconds() / 60  # em minutos
            
            # Calcular velocidade se não estiver disponível
            if 'speed' not in df.columns or df['speed'].isna().all():
                time_diff_seconds = df['time'].diff().dt.total_seconds()
                # Filtrar diferenças de tempo muito pequenas ou negativas
                time_diff_seconds = time_diff_seconds.clip(lower=0.1)
                df['speed'] = df['distance'] / (time_diff_seconds / 3600)  # km/h
                df['speed'] = df['speed'].fillna(0)
                # Limitar velocidade máxima razoável (ex: 50 km/h para corrida)
                df['speed'] = df['speed'].clip(upper=50)
            
            # Calcular pace (min/km)
            # Usar velocidade mínima de 1 km/h para evitar pace extremo (> 60 min/km)
            df['pace'] = 60 / df['speed'].clip(lower=1.0)
            # Limitar pace máximo a 30 min/km (valores acima são provavelmente erros)
            df['pace'] = df['pace'].clip(upper=30.0)
            # Nota: Suavização será aplicada depois se habilitada pelo usuário
            
            # Extrair nome do treino
            track_name = 'Treino'
            name_elem = root.find('.//gpx:trk/gpx:name', ns)
            if name_elem is not None and name_elem.text:
                track_name = name_elem.text
            
            # Metadados
            metadata = {
                'name': track_name,
                'start_time': df['time'].iloc[0],
                'end_time': df['time'].iloc[-1],
                'duration': (df['time'].iloc[-1] - df['time'].iloc[0]).total_seconds() / 60,  # minutos
                'total_distance': df['distance_accumulated'].iloc[-1],  # km
                'avg_speed': df['speed'].mean(),
                'max_speed': df['speed'].max(),
                'avg_heart_rate': df['heart_rate'].mean() if 'heart_rate' in df.columns and not df['heart_rate'].isna().all() else None,
                'max_heart_rate': df['heart_rate'].max() if 'heart_rate' in df.columns and not df['heart_rate'].isna().all() else None,
                'elevation_gain': df['elevation'].diff().clip(lower=0).sum() if 'elevation' in df.columns and not df['elevation'].isna().all() else None,
                'elevation_loss': abs(df['elevation'].diff().clip(upper=0).sum()) if 'elevation' in df.columns and not df['elevation'].isna().all() else None,
                'min_elevation': df['elevation'].min() if 'elevation' in df.columns and not df['elevation'].isna().all() else None,
                'max_elevation': df['elevation'].max() if 'elevation' in df.columns and not df['elevation'].isna().all() else None,
            }
            
            return df, metadata
        
        return pd.DataFrame(), {}
    
    except Exception as e:
        st.error(f"Erro ao processar arquivo: {e}")
        return pd.DataFrame(), {}


def create_map(df):
    """
    Cria um mapa interativo com a rota do treino.
    """
    if df.empty:
        return None
    
    # Centro do mapa
    center_lat = df['latitude'].mean()
    center_lon = df['longitude'].mean()
    
    # Criar mapa
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=13,
        tiles='OpenStreetMap'
    )
    
    # Adicionar rota
    route_coords = [[row['latitude'], row['longitude']] for _, row in df.iterrows()]
    
    # Colorir rota por velocidade se disponível
    if 'speed' in df.columns and not df['speed'].isna().all():
        # Criar PolyLine colorida por velocidade
        for i in range(len(route_coords) - 1):
            speed = df.iloc[i]['speed']
            # Normalizar velocidade para cor (0-100 km/h -> azul a vermelho)
            color_intensity = min(255, int((speed / 20) * 255))
            color = f'#{max(0, 255-color_intensity):02x}{min(255, color_intensity):02x}00'
            
            folium.PolyLine(
                [route_coords[i], route_coords[i+1]],
                color=color,
                weight=4,
                opacity=0.8
            ).add_to(m)
    else:
        folium.PolyLine(
            route_coords,
            color='blue',
            weight=4,
            opacity=0.8
        ).add_to(m)
    
    # Marcar início e fim
    folium.Marker(
        [df['latitude'].iloc[0], df['longitude'].iloc[0]],
        popup='Início',
        icon=folium.Icon(color='green', icon='play')
    ).add_to(m)
    
    folium.Marker(
        [df['latitude'].iloc[-1], df['longitude'].iloc[-1]],
        popup='Fim',
        icon=folium.Icon(color='red', icon='stop')
    ).add_to(m)
    
    return m


def format_duration(minutes):
    """Formata duração em minutos para formato legível."""
    hours = int(minutes // 60)
    mins = int(minutes % 60)
    if hours > 0:
        return f"{hours}h {mins}min"
    return f"{mins}min"


def format_split_time(minutes):
    """Formata tempo de split em formato mm:ss."""
    mins = int(minutes)
    secs = int((minutes % 1) * 60)
    return f"{mins}:{secs:02d}"


def format_pace(minutes_per_km):
    """Formata pace em formato mm:ss min/km."""
    try:
        if pd.isna(minutes_per_km) or minutes_per_km <= 0 or np.isinf(minutes_per_km):
            return "-"
        mins = int(minutes_per_km)
        secs = int(round((minutes_per_km % 1) * 60))
        # Garantir que segundos não ultrapassem 59
        if secs >= 60:
            mins += 1
            secs = 0
        return f"{mins}:{secs:02d} min/km"
    except (ValueError, TypeError):
        return "-"


def smooth_data(series, method='savgol', window=11, polyorder=3):
    """
    Suaviza uma série de dados para eliminar ruídos.
    
    Args:
        series: pd.Series com os dados
        method: método de suavização ('savgol', 'moving_avg', 'gaussian')
        window: tamanho da janela (deve ser ímpar para savgol)
        polyorder: ordem do polinômio para savgol (deve ser < window)
    
    Returns:
        pd.Series suavizada
    """
    if len(series) < window:
        return series
    
    # Garantir que window é ímpar
    window = window if window % 2 == 1 else window + 1
    
    if method == 'savgol':
        # Aproximação do filtro Savitzky-Golay usando média móvel ponderada
        # com pesos que aproximam um polinômio
        weights = np.ones(window) / window
        # Aplicar pesos gaussianos para melhor suavização
        x = np.arange(window) - window // 2
        gaussian_weights = np.exp(-0.5 * (x / (window / 3)) ** 2)
        gaussian_weights = gaussian_weights / gaussian_weights.sum()
        smoothed = np.convolve(series.values, gaussian_weights, mode='same')
        return pd.Series(smoothed, index=series.index)
    
    elif method == 'moving_avg':
        return series.rolling(window=window, center=True, min_periods=1).mean()
    
    elif method == 'gaussian':
        # Filtro gaussiano usando convolução com pesos gaussianos
        x = np.arange(window) - window // 2
        sigma = window / 3
        gaussian_weights = np.exp(-0.5 * (x / sigma) ** 2)
        gaussian_weights = gaussian_weights / gaussian_weights.sum()
        smoothed = np.convolve(series.values, gaussian_weights, mode='same')
        return pd.Series(smoothed, index=series.index)
    
    else:
        return series


def apply_smoothing_to_dataframe(df, columns_to_smooth=None, method='savgol', window=11):
    """
    Aplica suavização em colunas específicas do DataFrame.
    
    Args:
        df: DataFrame com os dados
        columns_to_smooth: lista de colunas para suavizar (None = todas numéricas relevantes)
        method: método de suavização
        window: tamanho da janela
    
    Returns:
        DataFrame com dados suavizados
    """
    df_smoothed = df.copy()
    
    if columns_to_smooth is None:
        columns_to_smooth = ['speed', 'pace', 'heart_rate', 'cadence', 'elevation']
    
    for col in columns_to_smooth:
        if col in df_smoothed.columns and not df_smoothed[col].isna().all():
            # Aplicar suavização apenas em valores não nulos
            mask = ~df_smoothed[col].isna()
            if mask.sum() > window:
                df_smoothed.loc[mask, col] = smooth_data(
                    df_smoothed.loc[mask, col], 
                    method=method, 
                    window=window
                )
    
    return df_smoothed


def main():
    # Header
    st.markdown('<h1 class="main-header">🏃 Dashboard de Treino GPX</h1>', unsafe_allow_html=True)
    
    # Sidebar - Upload de arquivo
    with st.sidebar:
        st.header("📁 Upload de Arquivo")
        uploaded_file = st.file_uploader(
            "Selecione um arquivo GPX",
            type=['gpx'],
            help="Faça upload de um arquivo GPX do seu treino"
        )
        
        if uploaded_file is not None:
            st.success(f"Arquivo carregado: {uploaded_file.name}")
        
        st.markdown("---")
        st.header("⚙️ Configurações")
        
        # Controle de suavização/interpolação
        enable_smoothing = st.checkbox(
            "Suavizar dados (eliminar ruídos)",
            value=True,
            help="Aplica interpolação para suavizar os dados e eliminar ruídos"
        )
        
        # Inicializar variáveis com valores padrão
        smoothing_method = 'savgol'
        smoothing_window = 11
        
        if enable_smoothing:
            smoothing_method = st.selectbox(
                "Método de suavização",
                options=['savgol', 'moving_avg', 'gaussian'],
                index=0,
                help="Escolha o método de suavização dos dados"
            )
            
            smoothing_window = st.slider(
                "Intensidade da suavização",
                min_value=5,
                max_value=31,
                value=11,
                step=2,
                help="Valores maiores suavizam mais, mas podem perder detalhes"
            )
    
    # Processar arquivo se foi carregado
    if uploaded_file is not None:
        # Salvar arquivo temporariamente
        with tempfile.NamedTemporaryFile(delete=False, suffix='.gpx') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        try:
            # Parse do arquivo
            with st.spinner('Processando arquivo GPX...'):
                df, metadata = parse_gpx_file(tmp_path)
            
            if df.empty:
                st.error("Não foi possível processar o arquivo GPX. Verifique se o arquivo está no formato correto.")
            else:
                # Aplicar suavização se habilitada
                if enable_smoothing:
                    with st.spinner('Aplicando suavização aos dados...'):
                        df = apply_smoothing_to_dataframe(
                            df, 
                            method=smoothing_method, 
                            window=smoothing_window
                        )
                
                # Abas principais para organizar o conteúdo
                tab_resumo, tab_mapa, tab_graficos, tab_analises, tab_dados = st.tabs([
                    "📊 Resumo",
                    "🗺️ Mapa",
                    "📈 Gráficos",
                    "🔍 Análises",
                    "📋 Dados"
                ])
                
                with tab_resumo:
                    st.subheader(f"📊 {metadata.get('name', 'Treino')}")
                    
                    # Métricas principais
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric(
                            "⏱️ Duração",
                            format_duration(metadata['duration'])
                        )
                    
                    with col2:
                        st.metric(
                            "📏 Distância",
                            f"{metadata['total_distance']:.2f} km"
                        )
                    
                    with col3:
                        st.metric(
                            "⚡ Velocidade Média",
                            f"{metadata['avg_speed']:.2f} km/h"
                        )
                    
                    with col4:
                        avg_pace_min = 60 / metadata['avg_speed']
                        st.metric(
                            "🏃 Pace Médio",
                            format_pace(avg_pace_min)
                        )
                    
                    # Métricas secundárias
                    col5, col6, col7, col8 = st.columns(4)
                    
                    with col5:
                        st.metric(
                            "🚀 Velocidade Máxima",
                            f"{metadata['max_speed']:.2f} km/h"
                        )
                    
                    if metadata.get('avg_heart_rate'):
                        with col6:
                            st.metric(
                                "❤️ FC Média",
                                f"{metadata['avg_heart_rate']:.0f} bpm"
                            )
                        
                        with col7:
                            st.metric(
                                "❤️ FC Máxima",
                                f"{metadata['max_heart_rate']:.0f} bpm"
                            )
                    else:
                        col6.empty()
                        col7.empty()
                    
                    if metadata.get('elevation_gain'):
                        with col8:
                            st.metric(
                                "⛰️ Ganho de Elevação",
                                f"{metadata['elevation_gain']:.0f} m"
                            )
                    else:
                        col8.empty()
                    
                    # Informações adicionais
                    with st.expander("ℹ️ Informações Detalhadas"):
                        col_info1, col_info2 = st.columns(2)
                        with col_info1:
                            st.write(f"**Início:** {metadata['start_time']}")
                            st.write(f"**Fim:** {metadata['end_time']}")
                        with col_info2:
                            if metadata.get('min_elevation'):
                                st.write(f"**Elevação Mínima:** {metadata['min_elevation']:.0f} m")
                                st.write(f"**Elevação Máxima:** {metadata['max_elevation']:.0f} m")
                            if metadata.get('elevation_loss'):
                                st.write(f"**Perda de Elevação:** {metadata['elevation_loss']:.0f} m")
                
                with tab_mapa:
                    st.subheader("🗺️ Mapa da Rota")
                    m = create_map(df)
                    if m:
                        st_folium(m, width=1200, height=400)
                
                with tab_graficos:
                    st.subheader("📈 Gráficos de Análise")
                    
                    # Gráfico 1: Velocidade
                    if 'speed' in df.columns and not df['speed'].isna().all():
                        fig1 = go.Figure()
                        fig1.add_trace(go.Scatter(
                            x=df['distance_accumulated'],
                            y=df['speed'],
                            mode='lines',
                            name='Velocidade',
                            line=dict(color='#1f77b4', width=2),
                            fill='tozeroy',
                            fillcolor='rgba(31, 119, 180, 0.2)'
                        ))
                        fig1.update_layout(
                            title='Velocidade ao Longo da Distância',
                            xaxis_title='Distância (km)',
                            yaxis_title='Velocidade (km/h)',
                            height=280,
                            template='plotly_white',
                            hovermode='x unified',
                            margin=dict(l=10, r=10, t=40, b=10)
                        )
                        st.plotly_chart(fig1, use_container_width=True)
                    
                    # Gráficos lado a lado
                    col_chart1, col_chart2 = st.columns(2)
                    
                    # Gráfico 2: Elevação
                    if 'elevation' in df.columns and not df['elevation'].isna().all():
                        with col_chart1:
                            fig2 = go.Figure()
                            fig2.add_trace(go.Scatter(
                                x=df['distance_accumulated'],
                                y=df['elevation'],
                                mode='lines',
                                name='Elevação',
                                line=dict(color='#2ca02c', width=2),
                                fill='tozeroy',
                                fillcolor='rgba(44, 160, 44, 0.2)'
                            ))
                            fig2.update_layout(
                                title='Perfil de Elevação',
                                xaxis_title='Distância (km)',
                                yaxis_title='Elevação (m)',
                                height=280,
                                template='plotly_white',
                                hovermode='x unified',
                                margin=dict(l=10, r=10, t=40, b=10)
                            )
                            st.plotly_chart(fig2, use_container_width=True)
                    
                    # Gráfico 3: Heart Rate
                    if 'heart_rate' in df.columns and not df['heart_rate'].isna().all():
                        with col_chart2:
                            fig3 = go.Figure()
                            fig3.add_trace(go.Scatter(
                                x=df['distance_accumulated'],
                                y=df['heart_rate'],
                                mode='lines',
                                name='Frequência Cardíaca',
                                line=dict(color='#d62728', width=2),
                                fill='tozeroy',
                                fillcolor='rgba(214, 39, 40, 0.2)'
                            ))
                            fig3.update_layout(
                                title='Frequência Cardíaca ao Longo da Distância',
                                xaxis_title='Distância (km)',
                                yaxis_title='Frequência Cardíaca (bpm)',
                                height=280,
                                template='plotly_white',
                                hovermode='x unified',
                                margin=dict(l=10, r=10, t=40, b=10)
                            )
                            st.plotly_chart(fig3, use_container_width=True)
                    
                    # Gráficos adicionais
                    col_chart3, col_chart4 = st.columns(2)
                    
                    # Gráfico 4: Pace
                    if 'pace' in df.columns:
                        with col_chart3:
                            fig4 = go.Figure()
                            fig4.add_trace(go.Scatter(
                                x=df['distance_accumulated'],
                                y=df['pace'],
                                mode='lines',
                                name='Pace',
                                line=dict(color='#9467bd', width=2),
                                fill='tozeroy',
                                fillcolor='rgba(148, 103, 189, 0.2)'
                            ))
                            # Definir range razoável no eixo Y (pace já está limitado no cálculo)
                            pace_min = max(2.0, df['pace'].min() - 0.5)
                            pace_max = min(15.0, df['pace'].max() + 0.5)
                            
                            # Formatar tooltip para mostrar pace formatado
                            fig4.update_layout(
                                title='Pace ao Longo da Distância',
                                xaxis_title='Distância (km)',
                                yaxis_title='Pace (min/km)',
                                height=280,
                                template='plotly_white',
                                hovermode='x unified',
                                yaxis=dict(range=[pace_min, pace_max]),
                                margin=dict(l=10, r=10, t=40, b=10)
                            )
                            # Atualizar tooltip para mostrar pace formatado
                            fig4.update_traces(
                                hovertemplate='Distância: %{x:.2f} km<br>Pace: %{customdata}<extra></extra>',
                                customdata=[format_pace(p) for p in df['pace']]
                            )
                            st.plotly_chart(fig4, use_container_width=True)
                    
                    # Gráfico 5: Cadência
                    if 'cadence' in df.columns and not df['cadence'].isna().all():
                        with col_chart4:
                            fig5 = go.Figure()
                            fig5.add_trace(go.Scatter(
                                x=df['distance_accumulated'],
                                y=df['cadence'],
                                mode='lines',
                                name='Cadência',
                                line=dict(color='#ff7f0e', width=2),
                                fill='tozeroy',
                                fillcolor='rgba(255, 127, 14, 0.2)'
                            ))
                            fig5.update_layout(
                                title='Cadência ao Longo da Distância',
                                xaxis_title='Distância (km)',
                                yaxis_title='Cadência (spm)',
                                height=280,
                                template='plotly_white',
                                hovermode='x unified',
                                margin=dict(l=10, r=10, t=40, b=10)
                            )
                            st.plotly_chart(fig5, use_container_width=True)
                
                with tab_analises:
                    # Abas para organizar análises avançadas
                    tab1, tab2, tab3, tab4 = st.tabs([
                        "📈 Distribuições", 
                        "⚡ Performance", 
                        "🎯 Análise de Splits", 
                        "🔗 Correlações"
                    ])
                
                with tab1:
                    # Distribuição de Velocidade
                    if 'speed' in df.columns and not df['speed'].isna().all():
                        col_dist1, col_dist2 = st.columns(2)
                        
                        with col_dist1:
                            fig_dist_speed = go.Figure()
                            fig_dist_speed.add_trace(go.Histogram(
                                x=df['speed'],
                                nbinsx=30,
                                name='Velocidade',
                                marker_color='#1f77b4',
                                opacity=0.7
                            ))
                            fig_dist_speed.update_layout(
                                title='Distribuição de Velocidade',
                                xaxis_title='Velocidade (km/h)',
                                yaxis_title='Frequência',
                                height=250,
                                template='plotly_white'
                            )
                            st.plotly_chart(fig_dist_speed, use_container_width=True)
                        
                        # Distribuição de Frequência Cardíaca
                        if 'heart_rate' in df.columns and not df['heart_rate'].isna().all():
                            with col_dist2:
                                fig_dist_hr = go.Figure()
                                fig_dist_hr.add_trace(go.Histogram(
                                    x=df['heart_rate'],
                                    nbinsx=30,
                                    name='Frequência Cardíaca',
                                    marker_color='#d62728',
                                    opacity=0.7
                                ))
                                fig_dist_hr.update_layout(
                                    title='Distribuição de Frequência Cardíaca',
                                    xaxis_title='Frequência Cardíaca (bpm)',
                                    yaxis_title='Frequência',
                                    height=250,
                                    template='plotly_white'
                                )
                                st.plotly_chart(fig_dist_hr, use_container_width=True)
                    
                    # Zonas de Frequência Cardíaca
                    if 'heart_rate' in df.columns and not df['heart_rate'].isna().all():
                        st.markdown("#### ❤️ Zonas de Frequência Cardíaca")
                        hr_max = df['heart_rate'].max()
                        hr_min = df['heart_rate'].min()
                        
                        # Calcular tempo em cada zona (estimativa baseada em % da FC máx)
                        if hr_max > 0:
                            zones = {
                                'Zona 1 (50-60%)': (hr_max * 0.50, hr_max * 0.60),
                                'Zona 2 (60-70%)': (hr_max * 0.60, hr_max * 0.70),
                                'Zona 3 (70-80%)': (hr_max * 0.70, hr_max * 0.80),
                                'Zona 4 (80-90%)': (hr_max * 0.80, hr_max * 0.90),
                                'Zona 5 (90-100%)': (hr_max * 0.90, hr_max * 1.00)
                            }
                            
                            zone_counts = {}
                            for zone_name, (zone_min, zone_max) in zones.items():
                                count = len(df[(df['heart_rate'] >= zone_min) & (df['heart_rate'] < zone_max)])
                                zone_counts[zone_name] = count
                            
                            fig_zones = go.Figure(data=[
                                go.Bar(
                                    x=list(zone_counts.keys()),
                                    y=list(zone_counts.values()),
                                    marker_color=['#2ca02c', '#ff7f0e', '#ffbb78', '#d62728', '#8c564b']
                                )
                            ])
                            fig_zones.update_layout(
                                title='Tempo em Zonas de Frequência Cardíaca',
                                xaxis_title='Zona',
                                yaxis_title='Número de Pontos',
                                height=250,
                                template='plotly_white'
                            )
                            st.plotly_chart(fig_zones, use_container_width=True)
                
                with tab2:
                    # Pace por Quilômetro (Splits)
                    if 'distance_accumulated' in df.columns and 'time' in df.columns:
                        st.markdown("#### 🏃 Pace por Quilômetro")
                        # Calcular pace por km
                        km_splits = []
                        for km in range(1, int(df['distance_accumulated'].max()) + 1):
                            km_data = df[(df['distance_accumulated'] >= km - 1) & (df['distance_accumulated'] < km)]
                            if not km_data.empty:
                                time_diff = (km_data['time'].iloc[-1] - km_data['time'].iloc[0]).total_seconds() / 60
                                if time_diff > 0:
                                    pace = time_diff  # minutos por km
                                    km_splits.append({'km': km, 'pace': pace})
                        
                        if km_splits:
                            splits_df = pd.DataFrame(km_splits)
                            fig_splits = go.Figure()
                            fig_splits.add_trace(go.Bar(
                                x=splits_df['km'],
                                y=splits_df['pace'],
                                marker_color='#9467bd',
                                name='Pace',
                                text=[format_pace(p) for p in splits_df['pace']],
                                textposition='outside'
                            ))
                            # Linha média
                            avg_pace = splits_df['pace'].mean()
                            fig_splits.add_hline(
                                y=avg_pace,
                                line_dash="dash",
                                line_color="red",
                                annotation_text=f"Média: {format_pace(avg_pace)}"
                            )
                            fig_splits.update_layout(
                                title='Pace por Quilômetro',
                                xaxis_title='Quilômetro',
                                yaxis_title='Pace (min/km)',
                                height=320,
                                template='plotly_white'
                            )
                            st.plotly_chart(fig_splits, use_container_width=True)
                    
                    # Gradiente de Elevação
                    if 'elevation' in df.columns and 'distance_accumulated' in df.columns:
                        st.markdown("#### ⛰️ Gradiente de Elevação")
                        # Calcular gradiente (elevação ganha / distância)
                        df['gradient'] = df['elevation'].diff() / (df['distance_accumulated'].diff() * 1000 + 0.001) * 100
                        df['gradient'] = df['gradient'].fillna(0)
                        
                        fig_gradient = go.Figure()
                        colors = ['red' if g > 0 else 'blue' for g in df['gradient']]
                        fig_gradient.add_trace(go.Scatter(
                            x=df['distance_accumulated'],
                            y=df['gradient'],
                            mode='lines',
                            name='Gradiente',
                            line=dict(color='#2ca02c', width=2),
                            fill='tozeroy',
                            fillcolor='rgba(44, 160, 44, 0.2)'
                        ))
                        fig_gradient.add_hline(y=0, line_dash="dash", line_color="gray")
                        fig_gradient.update_layout(
                            title='Gradiente de Elevação (%)',
                            xaxis_title='Distância (km)',
                            yaxis_title='Gradiente (%)',
                            height=300,
                            template='plotly_white',
                            hovermode='x unified'
                        )
                        st.plotly_chart(fig_gradient, use_container_width=True)
                
                with tab3:
                    # Métricas Detalhadas por Quilômetro
                    if 'distance_accumulated' in df.columns and 'time' in df.columns:
                        st.markdown("#### 📊 Métricas por Quilômetro")
                        
                        # Calcular métricas para cada km
                        km_metrics = []
                        max_km = int(df['distance_accumulated'].max())
                        
                        for km in range(1, max_km + 1):
                            km_data = df[(df['distance_accumulated'] >= km - 1) & (df['distance_accumulated'] < km)]
                            
                            if not km_data.empty:
                                # Tempo do split
                                time_start = km_data['time'].iloc[0]
                                time_end = km_data['time'].iloc[-1]
                                split_time = (time_end - time_start).total_seconds() / 60  # minutos
                                
                                # Distância real do split
                                split_distance = km_data['distance_accumulated'].iloc[-1] - km_data['distance_accumulated'].iloc[0]
                                
                                # Pace (min/km) - usar distância real ou 1km se muito pequena
                                effective_distance = max(split_distance, 0.1)  # mínimo 100m para evitar divisão por zero
                                pace = split_time / effective_distance if effective_distance > 0 else 0
                                
                                # Velocidade média
                                avg_speed = km_data['speed'].mean() if 'speed' in km_data.columns else None
                                
                                # Frequência cardíaca
                                avg_hr = km_data['heart_rate'].mean() if 'heart_rate' in km_data.columns and not km_data['heart_rate'].isna().all() else None
                                max_hr = km_data['heart_rate'].max() if 'heart_rate' in km_data.columns and not km_data['heart_rate'].isna().all() else None
                                
                                # Elevação
                                elevation_start = km_data['elevation'].iloc[0] if 'elevation' in km_data.columns else None
                                elevation_end = km_data['elevation'].iloc[-1] if 'elevation' in km_data.columns else None
                                elevation_gain = (km_data['elevation'].diff().clip(lower=0).sum() 
                                                 if 'elevation' in km_data.columns and not km_data['elevation'].isna().all() else None)
                                
                                # Cadência
                                avg_cadence = km_data['cadence'].mean() if 'cadence' in km_data.columns and not km_data['cadence'].isna().all() else None
                                
                                km_metrics.append({
                                    'km': km,
                                    'tempo': format_split_time(split_time),
                                    'pace': format_pace(pace),
                                    'pace_raw': pace,  # Manter valor numérico para cálculos
                                    'velocidade_media': f"{avg_speed:.2f}" if avg_speed else "-",
                                    'fc_media': f"{avg_hr:.0f}" if avg_hr else "-",
                                    'fc_max': f"{max_hr:.0f}" if max_hr else "-",
                                    'elevacao_inicio': f"{elevation_start:.0f}" if elevation_start else "-",
                                    'elevacao_fim': f"{elevation_end:.0f}" if elevation_end else "-",
                                    'ganho_elevacao': f"{elevation_gain:.0f}" if elevation_gain else "-",
                                    'cadencia_media': f"{avg_cadence:.0f}" if avg_cadence else "-"
                                })
                        
                        if km_metrics:
                            # Criar DataFrame para exibição
                            metrics_df = pd.DataFrame(km_metrics)
                            
                            # Configurar colunas para exibição
                            display_cols = ['km', 'tempo', 'pace', 'velocidade_media']
                            if any(m.get('fc_media', '-') != '-' for m in km_metrics):
                                display_cols.extend(['fc_media', 'fc_max'])
                            if any(m.get('ganho_elevacao', '-') != '-' for m in km_metrics):
                                display_cols.extend(['elevacao_inicio', 'elevacao_fim', 'ganho_elevacao'])
                            if any(m.get('cadencia_media', '-') != '-' for m in km_metrics):
                                display_cols.append('cadencia_media')
                            
                            # Renomear colunas para exibição
                            rename_dict = {
                                'km': 'KM',
                                'tempo': 'Tempo',
                                'pace': 'Pace (min/km)',
                                'velocidade_media': 'Vel. Média (km/h)',
                                'fc_media': 'FC Média (bpm)',
                                'fc_max': 'FC Máx (bpm)',
                                'elevacao_inicio': 'Elev. Início (m)',
                                'elevacao_fim': 'Elev. Fim (m)',
                                'ganho_elevacao': 'Ganho Elev. (m)',
                                'cadencia_media': 'Cadência (spm)'
                            }
                            
                            display_df = metrics_df[display_cols].copy()
                            display_df = display_df.rename(columns=rename_dict)
                            
                            # Exibir tabela com estilo
                            st.dataframe(
                                display_df,
                                use_container_width=True,
                                hide_index=True,
                                height=400
                            )
                            
                            # Estatísticas resumidas
                            st.markdown("##### 📈 Resumo das Métricas")
                            col_sum1, col_sum2, col_sum3, col_sum4 = st.columns(4)
                            
                            with col_sum1:
                                # Usar pace_raw para cálculos
                                if 'pace_raw' in metrics_df.columns:
                                    avg_pace = metrics_df['pace_raw'].mean()
                                else:
                                    # Fallback: tentar extrair de pace formatado
                                    avg_pace = pd.to_numeric(metrics_df['pace'], errors='coerce').mean()
                                st.metric("Pace Médio", format_pace(avg_pace))
                            
                            with col_sum2:
                                speeds = []
                                for m in km_metrics:
                                    if m['velocidade_media'] != '-':
                                        try:
                                            speeds.append(float(m['velocidade_media']))
                                        except (ValueError, TypeError):
                                            pass
                                if speeds:
                                    st.metric("Velocidade Média", f"{np.mean(speeds):.2f} km/h")
                            
                            with col_sum3:
                                hrs = []
                                for m in km_metrics:
                                    if m['fc_media'] != '-':
                                        try:
                                            hrs.append(float(m['fc_media']))
                                        except (ValueError, TypeError):
                                            pass
                                if hrs:
                                    st.metric("FC Média Geral", f"{np.mean(hrs):.0f} bpm")
                            
                            with col_sum4:
                                elevations = []
                                for m in km_metrics:
                                    if m['ganho_elevacao'] != '-':
                                        try:
                                            elevations.append(float(m['ganho_elevacao']))
                                        except (ValueError, TypeError):
                                            pass
                                if elevations:
                                    total_gain = sum(elevations)
                                    st.metric("Ganho Total Elevação", f"{total_gain:.0f} m")
                            
                            # Gráfico de Pace por Split
                            if 'pace_raw' in metrics_df.columns:
                                st.markdown("##### 🏃 Pace por Split")
                                fig_pace_splits = go.Figure()
                                
                                # Extrair valores de pace
                                pace_values = metrics_df['pace_raw'].values
                                km_numbers = metrics_df['km'].values
                                
                                # Calcular pace médio para linha de referência
                                avg_pace_value = metrics_df['pace_raw'].mean()
                                
                                # Criar gráfico de barras
                                fig_pace_splits.add_trace(go.Bar(
                                    x=km_numbers,
                                    y=pace_values,
                                    name='Pace',
                                    marker=dict(
                                        color=pace_values,
                                        colorscale='RdYlGn',
                                        reversescale=True,
                                        showscale=True,
                                        colorbar=dict(title="Pace (min/km)")
                                    ),
                                    text=[format_pace(p) for p in pace_values],
                                    textposition='outside',
                                    hovertemplate='KM %{x}<br>Pace: %{customdata}<extra></extra>',
                                    customdata=[format_pace(p) for p in pace_values]
                                ))
                                
                                # Adicionar linha média
                                fig_pace_splits.add_hline(
                                    y=avg_pace_value,
                                    line_dash="dash",
                                    line_color="red",
                                    annotation_text=f"Média: {format_pace(avg_pace_value)}",
                                    annotation_position="right"
                                )
                                
                                fig_pace_splits.update_layout(
                                    title='Pace por Quilômetro (Splits)',
                                    xaxis_title='Quilômetro',
                                    yaxis_title='Pace (min/km)',
                                    height=320,
                                    template='plotly_white',
                                    showlegend=False,
                                    margin=dict(l=10, r=10, t=50, b=10)
                                )
                                
                                # Formatar eixo Y para mostrar valores numéricos
                                pace_min = max(2.0, pace_values.min() - 0.5)
                                pace_max = min(15.0, pace_values.max() + 0.5)
                                fig_pace_splits.update_yaxes(range=[pace_min, pace_max])
                                
                                st.plotly_chart(fig_pace_splits, use_container_width=True)
                    
                    # Análise de Splits (Primeira vs Segunda Metade)
                    if 'distance_accumulated' in df.columns:
                        total_distance = df['distance_accumulated'].iloc[-1]
                        midpoint = total_distance / 2
                        
                        first_half = df[df['distance_accumulated'] <= midpoint]
                        second_half = df[df['distance_accumulated'] > midpoint]
                        
                        if not first_half.empty and not second_half.empty:
                            st.markdown("#### 📊 Comparação: Primeira vs Segunda Metade")
                            
                            col_split1, col_split2 = st.columns(2)
                            
                            with col_split1:
                                st.metric("Primeira Metade", f"{midpoint:.2f} km")
                                if 'speed' in df.columns:
                                    st.metric("Velocidade Média", f"{first_half['speed'].mean():.2f} km/h")
                                if 'heart_rate' in df.columns and not first_half['heart_rate'].isna().all():
                                    st.metric("FC Média", f"{first_half['heart_rate'].mean():.0f} bpm")
                            
                            with col_split2:
                                st.metric("Segunda Metade", f"{total_distance - midpoint:.2f} km")
                                if 'speed' in df.columns:
                                    st.metric("Velocidade Média", f"{second_half['speed'].mean():.2f} km/h")
                                if 'heart_rate' in df.columns and not second_half['heart_rate'].isna().all():
                                    st.metric("FC Média", f"{second_half['heart_rate'].mean():.0f} bpm")
                            
                            # Gráfico comparativo
                            if 'speed' in df.columns:
                                fig_split = go.Figure()
                                fig_split.add_trace(go.Scatter(
                                    x=first_half['distance_accumulated'],
                                    y=first_half['speed'],
                                    mode='lines',
                                    name='Primeira Metade',
                                    line=dict(color='#1f77b4', width=2)
                                ))
                                fig_split.add_trace(go.Scatter(
                                    x=second_half['distance_accumulated'],
                                    y=second_half['speed'],
                                    mode='lines',
                                    name='Segunda Metade',
                                    line=dict(color='#d62728', width=2)
                                ))
                                fig_split.update_layout(
                                    title='Velocidade: Primeira vs Segunda Metade',
                                    xaxis_title='Distância (km)',
                                    yaxis_title='Velocidade (km/h)',
                                    height=280,
                                    template='plotly_white',
                                    hovermode='x unified'
                                )
                                st.plotly_chart(fig_split, use_container_width=True)
                    
                    # Distribuição de Velocidade por Segmentos
                    if 'speed' in df.columns and 'distance_accumulated' in df.columns:
                        st.markdown("#### 📈 Velocidade por Segmentos de 1km")
                        # Dividir em segmentos de 1km
                        max_km = int(df['distance_accumulated'].max())
                        segment_speeds = []
                        for km in range(max_km):
                            segment = df[(df['distance_accumulated'] >= km) & (df['distance_accumulated'] < km + 1)]
                            if not segment.empty and 'speed' in segment.columns:
                                avg_speed = segment['speed'].mean()
                                segment_speeds.append({'segment': f"{km}-{km+1}km", 'speed': avg_speed})
                        
                        if segment_speeds:
                            segments_df = pd.DataFrame(segment_speeds)
                            fig_segments = go.Figure()
                            fig_segments.add_trace(go.Bar(
                                x=segments_df['segment'],
                                y=segments_df['speed'],
                                marker_color='#ff7f0e',
                                name='Velocidade Média'
                            ))
                            fig_segments.update_layout(
                                title='Velocidade Média por Segmento de 1km',
                                xaxis_title='Segmento',
                                yaxis_title='Velocidade (km/h)',
                                height=280,
                                template='plotly_white',
                                xaxis_tickangle=-45
                            )
                            st.plotly_chart(fig_segments, use_container_width=True)
                
                with tab4:
                    # Correlações
                    st.markdown("#### 🔗 Análise de Correlações")
                    
                    col_corr1, col_corr2 = st.columns(2)
                    
                    # Velocidade vs Elevação
                    if 'speed' in df.columns and 'elevation' in df.columns:
                        with col_corr1:
                            # Amostrar para performance
                            sample_df = df[::10] if len(df) > 1000 else df
                            fig_corr1 = go.Figure()
                            fig_corr1.add_trace(go.Scatter(
                                x=sample_df['elevation'],
                                y=sample_df['speed'],
                                mode='markers',
                                marker=dict(
                                    size=5,
                                    color=sample_df['distance_accumulated'],
                                    colorscale='Viridis',
                                    showscale=True,
                                    colorbar=dict(title="Distância (km)")
                                ),
                                name='Velocidade vs Elevação'
                            ))
                            fig_corr1.update_layout(
                                title='Velocidade vs Elevação',
                                xaxis_title='Elevação (m)',
                                yaxis_title='Velocidade (km/h)',
                                height=280,
                                template='plotly_white'
                            )
                            st.plotly_chart(fig_corr1, use_container_width=True)
                    
                    # Frequência Cardíaca vs Velocidade
                    if 'heart_rate' in df.columns and 'speed' in df.columns:
                        with col_corr2:
                            sample_df = df[::10] if len(df) > 1000 else df
                            fig_corr2 = go.Figure()
                            fig_corr2.add_trace(go.Scatter(
                                x=sample_df['speed'],
                                y=sample_df['heart_rate'],
                                mode='markers',
                                marker=dict(
                                    size=5,
                                    color=sample_df['distance_accumulated'],
                                    colorscale='Reds',
                                    showscale=True,
                                    colorbar=dict(title="Distância (km)")
                                ),
                                name='FC vs Velocidade'
                            ))
                            fig_corr2.update_layout(
                                title='Frequência Cardíaca vs Velocidade',
                                xaxis_title='Velocidade (km/h)',
                                yaxis_title='Frequência Cardíaca (bpm)',
                                height=280,
                                template='plotly_white'
                            )
                            st.plotly_chart(fig_corr2, use_container_width=True)
                    
                    # Cadência vs Velocidade
                    if 'cadence' in df.columns and 'speed' in df.columns:
                        col_corr3, col_corr4 = st.columns(2)
                        with col_corr3:
                            sample_df = df[::10] if len(df) > 1000 else df
                            fig_corr3 = go.Figure()
                            fig_corr3.add_trace(go.Scatter(
                                x=sample_df['speed'],
                                y=sample_df['cadence'],
                                mode='markers',
                                marker=dict(
                                    size=5,
                                    color=sample_df['distance_accumulated'],
                                    colorscale='Blues',
                                    showscale=True,
                                    colorbar=dict(title="Distância (km)")
                                ),
                                name='Cadência vs Velocidade'
                            ))
                            fig_corr3.update_layout(
                                title='Cadência vs Velocidade',
                                xaxis_title='Velocidade (km/h)',
                                yaxis_title='Cadência (spm)',
                                height=280,
                                template='plotly_white'
                            )
                            st.plotly_chart(fig_corr3, use_container_width=True)
                    
                    # Matriz de Correlação
                    numeric_cols = ['speed', 'heart_rate', 'elevation', 'cadence', 'pace']
                    available_cols = [col for col in numeric_cols if col in df.columns and not df[col].isna().all()]
                    
                    if len(available_cols) >= 2:
                        with col_corr4:
                            corr_matrix = df[available_cols].corr()
                            fig_corr_matrix = go.Figure(data=go.Heatmap(
                                z=corr_matrix.values,
                                x=corr_matrix.columns,
                                y=corr_matrix.columns,
                                colorscale='RdBu',
                                zmid=0,
                                text=corr_matrix.values,
                                texttemplate='%{text:.2f}',
                                textfont={"size":10},
                                colorbar=dict(title="Correlação")
                            ))
                            fig_corr_matrix.update_layout(
                                title='Matriz de Correlação',
                                height=280,
                                template='plotly_white'
                            )
                            st.plotly_chart(fig_corr_matrix, use_container_width=True)
                
                with tab_dados:
                    st.subheader("📋 Dados Brutos")
                    st.caption("Primeiras 100 linhas dos dados do treino")
                    
                    # Selecionar colunas para exibir
                    available_cols = ['time', 'latitude', 'longitude', 'elevation', 
                                     'distance_accumulated', 'speed', 'pace', 'heart_rate', 'cadence']
                    cols_to_show = [col for col in available_cols if col in df.columns]
                    
                    st.dataframe(
                        df[cols_to_show].head(100),
                        use_container_width=True,
                        hide_index=True
                    )
                    
                    # Estatísticas descritivas
                    with st.expander("📊 Estatísticas Descritivas"):
                        numeric_cols = df[cols_to_show].select_dtypes(include=[np.number]).columns
                        if len(numeric_cols) > 0:
                            st.dataframe(
                                df[numeric_cols].describe(),
                                use_container_width=True
                            )
        
        finally:
            # Limpar arquivo temporário
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    
    else:
        # Mensagem inicial
        st.info("👆 Faça upload de um arquivo GPX no menu lateral para começar!")
        
        # Exemplo de uso
        with st.expander("ℹ️ Como usar"):
            st.markdown("""
            1. **Faça upload** de um arquivo GPX no menu lateral
            2. O dashboard será gerado automaticamente com:
               - Estatísticas do treino
               - Mapa interativo da rota
               - Gráficos de velocidade, elevação, frequência cardíaca, pace e cadência
            3. Explore os dados do seu treino!
            """)


if __name__ == "__main__":
    main()
