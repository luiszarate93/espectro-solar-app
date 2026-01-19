import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd

# Constantes físicas
h = 6.62607015e-34  # Constante de Planck (J·s)
c = 2.99792458e8    # Velocidad de la luz (m/s)
k_B = 1.380649e-23  # Constante de Boltzmann (J/K)

def planck_law(wavelength, T):
    """Ley de Planck para radiación de cuerpo negro (cuantizada)"""
    lambda_m = wavelength * 1e-9  # Convertir nm a m
    with np.errstate(over='ignore', invalid='ignore'):
        exponent = h * c / (lambda_m * k_B * T)
        # Evitar overflow
        exponent = np.clip(exponent, -700, 700)
        B = (2 * h * c**2 / lambda_m**5) / (np.exp(exponent) - 1)
    return B * 1e-9  # Normalizar

def rayleigh_jeans_law(wavelength, T):
    """Ley de Rayleigh-Jeans (límite clásico)"""
    lambda_m = wavelength * 1e-9
    B = (2 * c * k_B * T) / (lambda_m**4)
    return B * 1e-9

def wien_approximation(wavelength, T):
    """Aproximación de Wien (límite de λ pequeña)"""
    lambda_m = wavelength * 1e-9
    with np.errstate(over='ignore', invalid='ignore'):
        exponent = h * c / (lambda_m * k_B * T)
        exponent = np.clip(exponent, -700, 700)
        B = (2 * h * c**2 / lambda_m**5) * np.exp(-exponent)
    return B * 1e-9

def lambda_max_wien(T):
    """Ley de desplazamiento de Wien"""
    b = 2.897771955e-3  # m·K
    return (b / T) * 1e9  # Convertir a nm

# Configuración de la página
st.set_page_config(page_title="Espectro Solar - Química Cuántica", layout="wide")

st.title("☀️ Análisis del Espectro de Emisión Solar")
st.markdown("**Química Cuántica - Licenciatura en Química**")
st.write("Comparación experimental vs. modelos teóricos: cuantización de la energía")

# Sidebar
st.sidebar.header("⚙️ Parámetros")

# Upload de imagen
uploaded_file = st.file_uploader("📸 Sube la imagen del espectro solar experimental", 
                                 type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    # Columnas principales
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Espectro Experimental")
        st.image(image, use_container_width=True)
    
    with col2:
        st.subheader("Calibración de Ejes")
        
        st.write("**Rango espectral**")
        col_a, col_b = st.columns(2)
        with col_a:
            lambda_min = st.number_input("λ mínima (nm)", value=200.0, step=50.0)
        with col_b:
            lambda_max = st.number_input("λ máxima (nm)", value=3000.0, step=50.0)
        
        st.write("**Temperatura efectiva**")
        temperatura = st.slider("T (K)", 3000, 8000, 5778, step=50,
                               help="Temperatura efectiva del Sol ≈ 5778 K")
        
        # Calcular λ_max según Wien
        lambda_max_teorico = lambda_max_wien(temperatura)
        st.info(f"**Ley de Wien**: λ_máx = {lambda_max_teorico:.1f} nm a T = {temperatura} K")
    
    # Generar datos teóricos
    wavelengths = np.linspace(lambda_min, lambda_max, 1000)
    planck_data = planck_law(wavelengths, temperatura)
    rj_data = rayleigh_jeans_law(wavelengths, temperatura)
    wien_data = wien_approximation(wavelengths, temperatura)
    
    # Normalizar
    planck_norm = planck_data / np.max(planck_data)
    rj_norm = rj_data / np.max(planck_data)  # Normalizar con respecto a Planck
    wien_norm = wien_data / np.max(planck_data)
    
    # Gráfica comparativa
    st.subheader("Comparación: Modelos Cuántico vs. Clásico")
    
    # Opciones de visualización
    col_opt1, col_opt2, col_opt3 = st.columns(3)
    with col_opt1:
        mostrar_planck = st.checkbox("Ley de Planck", value=True)
    with col_opt2:
        mostrar_rj = st.checkbox("Rayleigh-Jeans", value=True)
    with col_opt3:
        mostrar_wien = st.checkbox("Aproximación de Wien", value=False)
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    if mostrar_planck:
        ax.plot(wavelengths, planck_norm, 'b-', linewidth=3, 
                label='Ley de Planck (cuántica)', alpha=0.9, zorder=3)
    
    if mostrar_rj:
        ax.plot(wavelengths, rj_norm, 'r--', linewidth=2.5, 
                label='Rayleigh-Jeans (clásica)', alpha=0.8, zorder=2)
    
    if mostrar_wien:
        ax.plot(wavelengths, wien_norm, 'g:', linewidth=2.5, 
                label='Aproximación de Wien', alpha=0.7, zorder=2)
    
    # Marcar λ_max teórico
    ax.axvline(lambda_max_teorico, color='purple', linestyle='-.', 
               linewidth=2, alpha=0.6, label=f'λ_máx (Wien) = {lambda_max_teorico:.0f} nm')
    
    # Regiones del espectro
    ax.axvspan(380, 750, alpha=0.15, color='yellow', label='Visible')
    ax.axvspan(lambda_min, 380, alpha=0.1, color='purple', label='UV')
    ax.axvspan(750, lambda_max, alpha=0.1, color='red', label='IR')
    
    ax.set_xlabel('Longitud de onda λ (nm)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Intensidad relativa (u.a.)', fontsize=13, fontweight='bold')
    ax.set_title(f'Radiación de Cuerpo Negro: T = {temperatura} K', 
                 fontsize=15, fontweight='bold')
    ax.legend(fontsize=10, loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim(lambda_min, lambda_max)
    ax.set_ylim(0, 1.1)
    
    st.pyplot(fig)
    
    # Análisis cuantitativo
    st.subheader("📊 Análisis Cuantitativo")
    
    col_q1, col_q2, col_q3 = st.columns(3)
    
    with col_q1:
        # Energía del fotón en λ_max
        E_foton = (h * c) / (lambda_max_teorico * 1e-9) / 1.602176634e-19  # en eV
        st.metric("Energía del fotón (λ_máx)", f"{E_foton:.2f} eV")
    
    with col_q2:
        # Temperatura de color
        st.metric("Temp. efectiva solar", f"{temperatura} K")
    
    with col_q3:
        # Energía térmica
        E_termica = k_B * temperatura / 1.602176634e-19
        st.metric("k_B·T", f"{E_termica:.3f} eV")
    
    # Información conceptual
    with st.expander("📚 Fundamentos de Química Cuántica"):
        st.markdown(f"""
        ### La Catástrofe Ultravioleta y el Nacimiento de la Mecánica Cuántica
        
        **Problema clásico**: La teoría clásica de Maxwell-Boltzmann predice que un cuerpo negro 
        debería emitir infinita energía en longitudes de onda cortas (λ → 0). Este resultado 
        absurdo se conoce como la **catástrofe ultravioleta**.
        
        #### Ley de Rayleigh-Jeans (Clásica)
        $$B_\\lambda(T) = \\frac{{2ck_B T}}{{\\lambda^4}}$$
        
        - Válida solo para λ grandes (región infrarroja)
        - Diverge cuando λ → 0 (¡predicción no física!)
        - Basada en el teorema de equipartición de energía clásico
        
        #### Ley de Planck (Cuántica, 1900)
        $$B_\\lambda(T) = \\frac{{2hc^2}}{{\\lambda^5}} \\frac{{1}}{{e^{{hc/\\lambda k_B T}} - 1}}$$
        
        **Hipótesis revolucionaria**: La energía electromagnética está **cuantizada** en paquetes 
        discretos (fotones) con energía:
        
        $$E = h\\nu = \\frac{{hc}}{{\\lambda}}$$
        
        Donde h = {h:.3e} J·s (constante de Planck)
        
        #### Ley de Desplazamiento de Wien
        $$\\lambda_{{\\text{{máx}}}} = \\frac{{b}}{{T}}$$
        
        Donde b = 2.898 × 10⁻³ m·K
        
        Para T = {temperatura} K: **λ_máx = {lambda_max_teorico:.1f} nm** ({
        "UV" if lambda_max_teorico < 380 else "Visible" if lambda_max_teorico < 750 else "IR"
        })
        
        #### Aproximación de Wien (λ pequeña)
        $$B_\\lambda(T) \\approx \\frac{{2hc^2}}{{\\lambda^5}} e^{{-hc/\\lambda k_B T}}$$
        
        Válida cuando \\(hc/\\lambda k_B T \\gg 1\\)
        
        ### Implicaciones para la Química
        
        1. **Espectroscopía**: Los átomos y moléculas absorben/emiten fotones con energías discretas
        2. **Estructura electrónica**: Los electrones ocupan niveles energéticos cuantizados
        3. **Reactividad química**: Las barreras de activación se relacionan con energías de fotones
        4. **Fotoquímica**: Solo fotones con E ≥ E_umbral pueden inducir reacciones
        """)
    
    # Sección de ejercicios
    with st.expander("✍️ Preguntas para Reflexionar"):
        st.markdown("""
        1. **¿Por qué falla Rayleigh-Jeans en UV?** Compara las curvas en λ < 500 nm
        
        2. **Calcular la energía de un fotón**: Si λ_máx = 500 nm, ¿cuál es E en eV?
           - Usa: E = hc/λ
           - Respuesta: E ≈ 2.48 eV
        
        3. **Límites asintóticos**:
           - ¿En qué región Rayleigh-Jeans ≈ Planck? (λ grandes)
           - ¿En qué región Wien ≈ Planck? (λ pequeñas)
        
        4. **Aplicación solar**: ¿Por qué el Sol emite principalmente en el visible?
           - Relaciona T_efectiva con λ_máx
        
        5. **Cuantización**: ¿Qué pasaría si h → 0? (límite clásico)
        """)
    
    # Descarga de datos
    st.sidebar.markdown("---")
    st.sidebar.subheader("📥 Exportar Resultados")
    
    df = pd.DataFrame({
        'lambda_nm': wavelengths,
        'Planck_norm': planck_norm,
        'RayleighJeans_norm': rj_norm,
        'Wien_approx_norm': wien_norm
    })
    
    csv = df.to_csv(index=False)
    st.sidebar.download_button(
        label="💾 Descargar datos (CSV)",
        data=csv,
        file_name=f'espectro_solar_T{temperatura}K.csv',
        mime='text/csv'
    )
    
    # Información de la gráfica
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=300, bbox_inches='tight')
    buf.seek(0)
    st.sidebar.download_button(
        label="📊 Descargar gráfica (PNG)",
        data=buf,
        file_name=f'espectro_comparacion_T{temperatura}K.png',
        mime='image/png'
    )

else:
    st.info("👆 Carga una imagen del espectro solar para comenzar el análisis")
    
    st.markdown("""
    ### 🎯 Objetivos de Aprendizaje
    
    1. Visualizar la **catástrofe ultravioleta** de la física clásica
    2. Comprender la **cuantización de la energía** (hipótesis de Planck)
    3. Relacionar espectros experimentales con modelos teóricos
    4. Aplicar la **ley de Wien** para determinar temperaturas efectivas
    5. Identificar los límites de validez de cada modelo
    
    ### 📋 Instrucciones
    
    1. **Obtén el espectro**: Fotografía o descarga una imagen del espectro solar
    2. **Carga la imagen**: Usa el botón superior
    3. **Calibra los ejes**: Ajusta λ_min y λ_max según tu imagen
    4. **Ajusta T**: Modifica la temperatura para comparar con el espectro experimental
    5. **Analiza**: Observa dónde coinciden/divergen los modelos clásico y cuántico
    6. **Exporta**: Descarga los datos para tu reporte de laboratorio
    
    ### 🔬 Contexto Histórico
    
    En 1900, Max Planck resolvió la catástrofe ultravioleta proponiendo que la energía 
    electromagnética está **cuantizada**. Esta hipótesis revolucionaria marcó el nacimiento 
    de la **mecánica cuántica** y fue fundamental para:
    
    - Efecto fotoeléctrico (Einstein, 1905)
    - Modelo atómico de Bohr (1913)
    - Dualidad onda-partícula (De Broglie, 1924)
    - Ecuación de Schrödinger (1926)
    """)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("**📚 Química Cuántica**")
st.sidebar.markdown("Licenciatura en Química")
st.sidebar.markdown("UAEH")

import io  # Agregar al inicio del código
