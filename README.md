# Proyecto: Detección de Diferentes Fases del Sueño mediante Análisis de EEG y SVM
## Realizado por Lucía Tejedor de la Cruz

## Objetivo

Desarrollar habilidades en el procesamiento y análisis de señales de electroencefalograma (EEG) para detectar y clasificar diferentes fases del sueño utilizando un clasificador basado en Máquinas de Vectores de Soporte (SVM) y análisis tiempo-frecuencia.

## Base de Datos

La base de datos utilizada en esta práctica proviene de un conjunto de datos de estudios de sueño, [PSG](https://www.physionet.org/content/sleep-edfx/1.0.0/#files-panel). Tendrán acceso a registros de señales EEG junto con las anotaciones correspondientes que indican las diferentes fases del sueño.

## Metodología

1. **Preprocesamiento de Datos**: Cargar y limpiar los datos de EEG, eliminando ruido y artefactos.
2. **Análisis Tiempo-Frecuencia**: Aplicar técnicas de análisis tiempo-frecuencia (por ejemplo, transformada de Fourier de ventana corta o wavelets) para extraer características relevantes de las señales EEG.
3. **Entrenamiento del Modelo**: Utilizar un clasificador basado en Máquinas de Vectores de Soporte (SVM) para entrenar un modelo de clasificación basado en las características extraídas.
4. **Evaluación del Modelo**: Evaluar el rendimiento del modelo utilizando métricas adecuadas y ajustar los parámetros según sea necesario.
5. **Informe Final**: Presentar un informe detallado que incluya la metodología, resultados obtenidos y conclusiones.

## Requisitos

El clasificador desarrollado debe estar basado en SVM y utilizar únicamente las señales de EEG y análisis tiempo-frecuencia para la extracción de características. Esto les permitirá aplicar los conocimientos teóricos adquiridos y adaptarlos a un contexto práctico.

## Resultados Esperados

Al finalizar la práctica, habrán adquirido una comprensión profunda del proceso de análisis de señales EEG y desarrollado competencias en el uso de herramientas de aprendizaje automático, específicamente SVM, para la clasificación de datos médicos. Además, estarán mejor preparados para enfrentar desafíos en el campo de la ingeniería biomédica y contribuir al desarrollo de soluciones innovadoras para el diagnóstico y tratamiento de trastornos del sueño.

## Paso 1: Preprocesamiento de Datos (6 pacientes)

En esta etapa se realiza la carga y filtrado de las señales EEG para 6 pacientes del dataset Sleep-EDF Expanded, utilizando los archivos PSG y Hypnogram originales de PhysioNet.

Se han aplicado los siguientes pasos para cada paciente:

- Carga de la señal EEG del canal Fpz-Cz
- Aplicación de un filtro paso banda (0.3–35 Hz) con un filtro Butterworth de orden 5
- Carga de las anotaciones de sueño desde los archivos Hypnogram

Los datos procesados se almacenan en una lista llamada `pacientes`, donde cada elemento es un diccionario con la información correspondiente a un paciente.


```python
!pip install pyEDFlib numpy scipy matplotlib

```

    Requirement already satisfied: pyEDFlib in c:\users\lucia\anaconda3\lib\site-packages (0.1.38)
    Requirement already satisfied: numpy in c:\users\lucia\anaconda3\lib\site-packages (1.26.4)
    Requirement already satisfied: scipy in c:\users\lucia\anaconda3\lib\site-packages (1.13.1)
    Requirement already satisfied: matplotlib in c:\users\lucia\anaconda3\lib\site-packages (3.9.2)
    Requirement already satisfied: contourpy>=1.0.1 in c:\users\lucia\anaconda3\lib\site-packages (from matplotlib) (1.2.0)
    Requirement already satisfied: cycler>=0.10 in c:\users\lucia\anaconda3\lib\site-packages (from matplotlib) (0.11.0)
    Requirement already satisfied: fonttools>=4.22.0 in c:\users\lucia\anaconda3\lib\site-packages (from matplotlib) (4.51.0)
    Requirement already satisfied: kiwisolver>=1.3.1 in c:\users\lucia\anaconda3\lib\site-packages (from matplotlib) (1.4.4)
    Requirement already satisfied: packaging>=20.0 in c:\users\lucia\anaconda3\lib\site-packages (from matplotlib) (24.1)
    Requirement already satisfied: pillow>=8 in c:\users\lucia\anaconda3\lib\site-packages (from matplotlib) (10.4.0)
    Requirement already satisfied: pyparsing>=2.3.1 in c:\users\lucia\anaconda3\lib\site-packages (from matplotlib) (3.1.2)
    Requirement already satisfied: python-dateutil>=2.7 in c:\users\lucia\anaconda3\lib\site-packages (from matplotlib) (2.9.0.post0)
    Requirement already satisfied: six>=1.5 in c:\users\lucia\anaconda3\lib\site-packages (from python-dateutil>=2.7->matplotlib) (1.16.0)



```python
import pyedflib
import numpy as np
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt
import os

psg_files = [
    "SC4001E0-PSG.edf", "SC4002E0-PSG.edf", "SC4011E0-PSG.edf",
    "SC4012E0-PSG.edf", "SC4021E0-PSG.edf", "SC4022E0-PSG.edf"
]

hypnogram_files = [
    "SC4001EC-Hypnogram.edf", "SC4002EC-Hypnogram.edf", "SC4011EH-Hypnogram.edf",
    "SC4012EC-Hypnogram.edf", "SC4021EH-Hypnogram.edf", "SC4022EJ-Hypnogram.edf"
]

data_path = "./data/"

# Filtro paso banda(0.3–35 Hz)
def butter_bandpass_filter(data, lowcut=0.3, highcut=35, fs=100, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)

pacientes = []

for i in range(6):
    print(f"Procesando Paciente {i+1}...")
    
    # Cargar señal PSG
    psg_path = os.path.join(data_path, psg_files[i])
    f_psg = pyedflib.EdfReader(psg_path)
    signal_labels = f_psg.getSignalLabels()
    
    # Suponemos canal EEG Fpz-Cz
    idx_eeg = signal_labels.index("EEG Fpz-Cz") if "EEG Fpz-Cz" in signal_labels else 0
    eeg_signal = f_psg.readSignal(idx_eeg)
    fs = int(f_psg.getSampleFrequency(idx_eeg))
    f_psg.close()

    # Filtrar señal
    eeg_filtered = butter_bandpass_filter(eeg_signal, fs=fs)

    # Cargar hypnograma
    hyp_path = os.path.join(data_path, hypnogram_files[i])
    f_ann = pyedflib.EdfReader(hyp_path)
    annotations = f_ann.readAnnotations()
    f_ann.close()

    # Guardar paciente como diccionario
    pacientes.append({
        "id": i+1,
        "fs": fs,
        "raw": eeg_signal,
        "filtered": eeg_filtered,
        "annotations": annotations,
        "psg_file": psg_files[i],
        "hyp_file": hypnogram_files[i]
    })

print("Carga y preprocesamiento completados.")

```

    Procesando Paciente 1...
    Procesando Paciente 2...
    Procesando Paciente 3...
    Procesando Paciente 4...
    Procesando Paciente 5...
    Procesando Paciente 6...
    Carga y preprocesamiento completados.


## Eliminación de artefactos oculares

El método consiste en proyectar la señal EOG sobre la señal EEG y sustraer esa componente. Esto permite reducir la contaminación del EEG sin eliminar componentes neuronales reales.

La fórmula utilizada es la siguiente:

$$
EEG_{\text{filtrado}} = EEG - \left( \frac{EEG \cdot EOG}{EOG \cdot EOG} \right) \cdot EOG
$$

Donde:
- EEG es la señal original de electroencefalografía.
- EOG es la señal de referencia ocular.
- $EEG_{\text{filtrado}}$  es la señal resultante sin artefactos.

Esta técnica corresponde a una proyección lineal clásica y es una forma efectiva de eliminar artefactos sin recurrir a métodos más complejos como ICA (Análisis de Componentes Independientes).

---


```python
import pyedflib
import numpy as np
import os

# Eliminación de artefactos oculares (EOG)
for i, paciente in enumerate(pacientes):
    print(f"Procesando artefactos Paciente {i+1} (señal completa)...")
    
    # Abrir EDF PSG
    f = pyedflib.EdfReader(os.path.join(data_path, paciente["psg_file"]))
    labels = f.getSignalLabels()

    # Leer EEG (canal Fpz-Cz)
    idx_eeg = labels.index("EEG Fpz-Cz")
    xEEG = f.readSignal(idx_eeg)

    # Leer EOG horizontal (si existe)
    if "EOG horizontal" in labels:
        idx_eog = labels.index("EOG horizontal")
        xEOG = f.readSignal(idx_eog)
    else:
        print(f"⚠️ Paciente {i+1} no tiene canal 'EOG horizontal'; usando ceros.")
        xEOG = np.zeros_like(xEEG)

    f.close()

    # Asegurar misma longitud
    L = min(len(xEEG), len(xEOG))
    xEEG = xEEG[:L]
    xEOG = xEOG[:L]

    # Calcular coeficiente de regresión w
    w = np.mean(xEOG * xEEG) / np.mean(xEOG**2)

    # Señal EEG limpia
    eeg_limpio = xEEG - w * xEOG

    # Guardar todo en el diccionario
    paciente["xEEG"]       = xEEG
    paciente["xEOG"]       = xEOG
    paciente["eeg_limpio"] = eeg_limpio
    paciente["w"]          = w

print("Eliminación de artefactos y guardado completo para todos los pacientes.")

```

    Procesando artefactos Paciente 1 (señal completa)...
    Procesando artefactos Paciente 2 (señal completa)...
    Procesando artefactos Paciente 3 (señal completa)...
    Procesando artefactos Paciente 4 (señal completa)...
    Procesando artefactos Paciente 5 (señal completa)...
    Procesando artefactos Paciente 6 (señal completa)...
    Eliminación de artefactos y guardado completo para todos los pacientes.



```python
from plotly.subplots import make_subplots
import plotly.graph_objects as go

fs = pacientes[0]["fs"]
dur = 60  # segundos a visualizar

for i in range(6):
    xEEG = pacientes[i]["xEEG"][:fs * dur]
    xEOG = pacientes[i]["xEOG"][:fs * dur]
    EEG_limpio = pacientes[i]["eeg_limpio"][:fs * dur]
    residuo = np.abs(EEG_limpio - xEEG)

    fig = make_subplots(rows=1, cols=2, subplot_titles=(
        f"Paciente {i+1} – EEG vs EOG", "Residuo EEG - EEG_limpio"
    ))

    fig.add_trace(go.Scatter(
        y=xEEG, mode="lines", name="EEG original"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        y=xEOG, mode="lines", name="EOG"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        y=EEG_limpio, mode="lines", name="EEG sin EOG"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        y=residuo, mode="lines", name="Residuo"
    ), row=1, col=2)

    fig.update_layout(
        height=500,
        title_text=f"Paciente {i+1} – Eliminación de artefactos oculares (60s)",
        showlegend=True
    )

    fig.show()
```













### Paso 2: Análisis Tiempo-Frecuencia

Se aplica la Transformada de Fourier de Ventana Corta (STFT) para analizar cómo evoluciona el contenido espectral de la señal EEG limpia a lo largo del tiempo. Se utiliza la función `specgram` de `matplotlib`, como en la práctica original.

Los parámetros aplicados son:

- `NFFT = 256`: tamaño de ventana de análisis
- `noverlap = 128`: superposición entre ventanas
- `Fs = 100 Hz`: frecuencia de muestreo

Se genera un espectrograma para cada paciente, correspondiente a los primeros 60 segundos de EEG corregido. Este análisis permite identificar cambios de frecuencia que pueden reflejar transiciones entre etapas del sueño o eventos específicos como microdespertares.


```python
import matplotlib.pyplot as plt

fs = pacientes[0]["fs"]
dur = 60  # duración del fragmento en segundos
N = fs * dur

for i in range(6):
    señal = pacientes[i]["eeg_limpio"][:N]

    plt.figure(figsize=(10, 4))
    plt.specgram(señal, NFFT=256, Fs=fs, noverlap=128, cmap="plasma")
    plt.colorbar(label='dB')
    plt.title(f"Paciente {i+1} – Espectrograma EEG limpio (60s)")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Frecuencia (Hz)")
    plt.tight_layout()
    plt.show()
```


    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_8_0.png)
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_8_1.png)
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_8_2.png)
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_8_3.png)
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_8_4.png)
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_8_5.png)
    


Además del espectrograma, se incluyen dos métodos adicionales para caracterizar el contenido espectral de la señal EEG:

### 1. Densidad Espectral de Potencia (PSD)

La PSD permite identificar qué frecuencias predominan en una señal EEG, indicando en qué bandas (delta, theta, alfa, beta) se concentra más potencia.

Se estima mediante el método de Welch, que promedia espectros de múltiples ventanas superpuestas para reducir la varianza.

#### Fórmula utilizada:

$$
PSD(f) = \frac{1}{N} \sum_{k=1}^{K} |X_k(f)|^2
$$

Donde:
- $ X_k(f)$: transformada de Fourier del segmento $k$
- $K$: número de segmentos
- $N$: número de puntos por ventana

Esta técnica permite obtener una representación estática del contenido frecuencial global de la señal.

---



```python
from scipy.signal import welch

fs = pacientes[0]["fs"]
dur = 60
N = fs * dur

for i in range(6):
    señal = pacientes[i]["eeg_limpio"][:N]

    freqs, psd = welch(señal, fs=fs, nperseg=512)

    plt.figure(figsize=(8, 4))
    plt.semilogy(freqs, psd)
    plt.title(f"Paciente {i+1} – Densidad Espectral de Potencia (PSD)")
    plt.xlabel("Frecuencia (Hz)")
    plt.ylabel("PSD [V²/Hz]")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
```


    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_10_0.png)
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_10_1.png)
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_10_2.png)
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_10_3.png)
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_10_4.png)
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_10_5.png)
    


### 2. Transformada Wavelet Continua (CWT)

Para observar cómo evolucionan las frecuencias a lo largo del tiempo, se aplica la Transformada Wavelet Continua (CWT), que proporciona una representación conjunta tiempo-frecuencia.

Se utiliza la wavelet madre de Morlet, adecuada para señales EEG por su buena resolución en frecuencia.

#### Fórmula utilizada:

$$
C(a, b) = \int_{-\infty}^{\infty} x(t) \cdot \psi^* \left( \frac{t - b}{a} \right) dt
$$

Donde:
- $a$: escala (relacionada con la frecuencia)
- $ b $: desplazamiento temporal
- $\psi$: wavelet madre (Morlet)
- $C(a,b)$: coeficiente que representa la magnitud de la señal en esa escala y tiempo

Esta transformada permite detectar eventos transitorios en frecuencias específicas, lo cual es útil en análisis de sueño o epilepsia.

---


```python
import pywt

for i in range(6):
    señal = pacientes[i]["eeg_limpio"][:N]

    # Descomposición con 5 niveles usando Daubechies 4
    coeffs = pywt.wavedec(señal, 'db4', level=5)
    etiquetas = ['A5', 'D5', 'D4', 'D3', 'D2', 'D1']  # A5 = aproximación final, Dn = detalles

    plt.figure(figsize=(10, 6))
    for j, coef in enumerate(coeffs):
        plt.subplot(6, 1, j+1)
        plt.plot(coef, color="black")
        plt.ylabel(etiquetas[j])
        plt.xticks([])
    plt.suptitle(f"Paciente {i+1} – Descomposición Wavelet (db4)", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()
```


    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_12_0.png)
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_12_1.png)
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_12_2.png)
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_12_3.png)
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_12_4.png)
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_12_5.png)
    



```python
fs = pacientes[0]["fs"]
epoch_s = 30
samples_per_epoch = fs * epoch_s

for i, paciente in enumerate(pacientes, 1):
    n_epochs_signal = len(paciente["eeg_limpio"]) // samples_per_epoch
    _, duraciones, etiquetas = paciente["annotations"]
    count_labels = 0
    for d in duraciones:
        count_labels += int(float(d) / epoch_s)
    
    print(f"Paciente {i}: épocas en señal = {n_epochs_signal}, etiquetas generadas = {count_labels}")
```

    Paciente 1: épocas en señal = 2650, etiquetas generadas = 2880
    Paciente 2: épocas en señal = 2830, etiquetas generadas = 2880
    Paciente 3: épocas en señal = 2802, etiquetas generadas = 2880
    Paciente 4: épocas en señal = 2850, etiquetas generadas = 2880
    Paciente 5: épocas en señal = 2804, etiquetas generadas = 2880
    Paciente 6: épocas en señal = 2756, etiquetas generadas = 2880


## Paso 3: Entrenamiento del Modelo SVM

En este paso se prepara un clasificador para predecir las fases del sueño a partir de las características extraídas de la señal EEG. Para ello, se utiliza una Máquina de Vectores de Soporte (SVM), que es un modelo de aprendizaje supervisado ampliamente usado en neurociencia y análisis de señales biomédicas.


## Paso 3.1: Extracción de Características EEG por Bandas

Antes de entrenar el clasificador SVM, es necesario transformar la señal EEG en un conjunto de características numéricas que representen información útil para la clasificación. En este caso, se emplea una técnica basada en el análisis de la **densidad espectral de potencia (PSD)** para extraer la energía contenida en distintas bandas de frecuencia.


### Ventaneo de la señal

La señal EEG se divide en ventanas de 30 segundos, ya que el hipnograma proporciona una etiqueta por cada intervalo de esa duración. Cada ventana es analizada por separado para obtener sus características.

### Bandas de frecuencia utilizadas

Se calcula la potencia espectral total de cada ventana en las siguientes bandas, comúnmente asociadas a distintas fases del sueño:

- **Delta (0.5 – 4 Hz)**: sueño profundo (fases N3 y N4)
- **Theta (4 – 8 Hz)**: somnolencia, transición a sueño
- **Alpha (8 – 13 Hz)**: relajación, ojos cerrados
- **Beta (13 – 30 Hz)**: vigilia activa y alerta

### Método de cálculo: PSD por Welch

Se aplica la función `scipy.signal.welch()` para estimar la densidad espectral de potencia de cada ventana, y luego se integra la potencia en cada banda:

$$
P_{\text{banda}} = \sum_{f_1}^{f_2} PSD(f)
$$

Donde $f_1$ y $f_2$ definen los límites de la banda (por ejemplo, para delta: 0.5–4 Hz).

Estas cuatro potencias forman el **vector de características** de entrada para el modelo.


### Etiquetas del hipnograma

A cada ventana se le asigna una etiqueta extraída del hipnograma, que indica la fase del sueño correspondiente. Las clases utilizadas son:

- 0: Fase W (vigilia)
- 1: Fase 1
- 2: Fase 2
- 3: Fase 3-4 (sueño profundo unificado)
- 4: Fase REM

Este conjunto de características (`X`) y etiquetas (`y`) es el que se utiliza para entrenar el clasificador SVM en el siguiente paso.

---


```python
import numpy as np
from scipy.signal import welch
from collections import Counter

# Reiniciar las listas de salida
X = []  # características
y = []  # etiquetas de sueño

# Mapeo de cadenas de Hypnogram a etiquetas
sleep_stage_map = {
    "Sleep stage W": "W",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",
    "Sleep stage R": "R"
}

fs = pacientes[0]["fs"]
epoch_s = 30  # segundos por época
samples_per_epoch = fs * epoch_s

for paciente in pacientes:
    # 1) Procesar las anotaciones
    t_onset, duraciones, etiquetas = paciente["annotations"]
    ann_labels = []
    for i in range(len(etiquetas)):
        # decodificar etiqueta
        try:
            label = etiquetas[i].decode("utf-8")
        except:
            label = str(etiquetas[i])
        if label.startswith("Sleep stage"):
            n_epochs = int(float(duraciones[i]) / epoch_s)
            ann_labels.extend([label] * n_epochs)
    paciente["ann_labels"] = ann_labels

    # 2) Segmentar el EEG limpio
    eeg = paciente["eeg_limpio"]
    n_epochs = min(len(eeg) // samples_per_epoch, len(ann_labels))

    for ep in range(n_epochs):
        start = ep * samples_per_epoch
        end   = start + samples_per_epoch
        segmento = eeg[start:end]

        # Características estadísticas
        m   = np.mean(segmento)
        sd  = np.std(segmento)
        eng = np.sum(segmento**2)

        # PSD y potencia en bandas
        freqs, psd = welch(segmento, fs=fs, nperseg=512)
        def banda(fmin, fmax):
            idx = (freqs >= fmin) & (freqs <= fmax)
            return np.trapz(psd[idx], freqs[idx])
        dlt  = banda(0.5, 4)
        tht  = banda(4,   8)
        alp  = banda(8,  13)
        bet  = banda(13, 30)

        X.append([m, sd, eng, dlt, tht, alp, bet])

        # 3) Etiqueta de sueño
        lbl_full = ann_labels[ep]
        y.append(sleep_stage_map.get(lbl_full, "Desconocido"))

print("Distribución de etiquetas:", Counter(y))
```

    Distribución de etiquetas: Counter({'W': 11340, 'N2': 2792, 'R': 1028, 'N3': 932, 'N1': 596, 'Desconocido': 4})



```python
import pandas as pd

columnas = ["Media", "Desviación", "Energía", "Delta", "Theta", "Alpha", "Beta"]
df = pd.DataFrame(X, columns=columnas)
df["Etiqueta"] = y

display(df.head(10))
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Media</th>
      <th>Desviación</th>
      <th>Energía</th>
      <th>Delta</th>
      <th>Theta</th>
      <th>Alpha</th>
      <th>Beta</th>
      <th>Etiqueta</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.408524</td>
      <td>36.362598</td>
      <td>3.967216e+06</td>
      <td>566.083261</td>
      <td>102.371874</td>
      <td>9.605491</td>
      <td>10.002687</td>
      <td>W</td>
    </tr>
    <tr>
      <th>1</th>
      <td>-0.518788</td>
      <td>26.354725</td>
      <td>2.084522e+06</td>
      <td>280.090327</td>
      <td>38.716231</td>
      <td>14.469369</td>
      <td>33.464249</td>
      <td>W</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.994892</td>
      <td>31.709162</td>
      <td>3.019382e+06</td>
      <td>431.928340</td>
      <td>23.365495</td>
      <td>12.455266</td>
      <td>16.023871</td>
      <td>W</td>
    </tr>
    <tr>
      <th>3</th>
      <td>-0.223372</td>
      <td>17.962927</td>
      <td>9.681499e+05</td>
      <td>185.623555</td>
      <td>16.115023</td>
      <td>14.582163</td>
      <td>7.371845</td>
      <td>W</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.177755</td>
      <td>16.994209</td>
      <td>8.665042e+05</td>
      <td>130.252618</td>
      <td>35.919511</td>
      <td>10.005585</td>
      <td>6.294963</td>
      <td>W</td>
    </tr>
    <tr>
      <th>5</th>
      <td>-0.099229</td>
      <td>28.791396</td>
      <td>2.486863e+06</td>
      <td>369.978537</td>
      <td>113.905451</td>
      <td>10.686937</td>
      <td>9.726653</td>
      <td>W</td>
    </tr>
    <tr>
      <th>6</th>
      <td>0.025760</td>
      <td>33.136708</td>
      <td>3.294126e+06</td>
      <td>552.286089</td>
      <td>62.754660</td>
      <td>17.270482</td>
      <td>44.491642</td>
      <td>W</td>
    </tr>
    <tr>
      <th>7</th>
      <td>0.675693</td>
      <td>34.722188</td>
      <td>3.618261e+06</td>
      <td>634.201730</td>
      <td>50.412754</td>
      <td>6.829029</td>
      <td>9.924510</td>
      <td>W</td>
    </tr>
    <tr>
      <th>8</th>
      <td>-0.032098</td>
      <td>21.288418</td>
      <td>1.359593e+06</td>
      <td>287.019686</td>
      <td>63.105034</td>
      <td>8.864001</td>
      <td>9.524622</td>
      <td>W</td>
    </tr>
    <tr>
      <th>9</th>
      <td>0.526510</td>
      <td>27.773646</td>
      <td>2.314958e+06</td>
      <td>423.496268</td>
      <td>36.858655</td>
      <td>8.628084</td>
      <td>18.349672</td>
      <td>W</td>
    </tr>
  </tbody>
</table>
</div>


## Paso 3.2: Clasificación con SVM y Comparación de Kernels

Con las características extraídas, se entrena un clasificador SVM para predecir la fase del sueño. Se comparan dos tipos de kernel:

### 1. Lineal
$$
K(\mathbf{x}, \mathbf{x}') = \mathbf{x}^T \mathbf{x}'
$$

### 2. RBF (Gaussiano)
$$
K(\mathbf{x}, \mathbf{x}') = \exp\left(-\frac{||\mathbf{x} - \mathbf{x}'||^2}{2\sigma^2} \right)
$$

Ambos modelos se entrenan con un 70% de los datos y se evalúan con el 30% restante. Las métricas evaluadas son precisión, recall, F1-score y matriz de confusión.

---


```python
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC, SVC
from sklearn.utils import resample
import numpy as np

# 1) División estratificada 70/30
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 2) Kernel Lineal (LinearSVC) sobre todo el set
clf_linear = LinearSVC(C=1, max_iter=5000, random_state=42)
clf_linear.fit(X_train, y_train)
y_pred_linear = clf_linear.predict(X_test)

# 3) Submuestreo balanceado para RBF
max_por_clase = 300

X_bal = []
y_bal = []
for clase in np.unique(y_train):
    Xi = [x for x, lab in zip(X_train, y_train) if lab == clase]
    yi = [lab for lab in y_train if lab == clase]
    n = min(len(yi), max_por_clase)
    Xi_sub, yi_sub = resample(Xi, yi, n_samples=n, random_state=42)
    X_bal.extend(Xi_sub)
    y_bal.extend(yi_sub)

X_bal = np.array(X_bal)
y_bal = np.array(y_bal)

# Entrenamos el SVC RBF sobre el set submuestreado
clf_rbf = SVC(kernel='rbf', C=1, gamma='scale')
clf_rbf.fit(X_bal, y_bal)
y_pred_rbf = clf_rbf.predict(X_test)

print(" Ambos modelos entrenados:")
print(f"- LinearSVC (full): {len(X_train)} muestras")
print(f"- SVC RBF (sub):   {len(X_bal)} muestras (≈{max_por_clase} por clase)")
```

     Ambos modelos entrenados:
    - LinearSVC (full): 11684 muestras
    - SVC RBF (sub):   1503 muestras (≈300 por clase)


### Visualización de la Frontera de Decisión: Reentrenamiento con Delta y Alpha

Para representar visualmente la frontera de decisión del clasificador SVM, se entrena un modelo utilizando únicamente dos características: **Delta** y **Alpha**. Esta elección se justifica tanto desde el punto de vista fisiológico como práctico:

- **Delta (0.5–4 Hz)** está fuertemente asociada con el sueño profundo (fases N3 y N4), y su potencia aumenta significativamente durante estas fases.
- **Alpha (8–13 Hz)** se relaciona con estados de relajación y vigilia con ojos cerrados, y tiende a desaparecer a medida que el sueño se profundiza.

La combinación de ambas bandas proporciona un buen contraste entre diferentes fases del sueño, especialmente entre vigilia y sueño profundo, lo cual es útil para la clasificación.
En la práctica 6, la visualización de la frontera de decisión se realiza entrenando un modelo sobre un conjunto de datos bidimensional (2 características). Aquí replicamos ese enfoque seleccionando Delta y Alpha para facilitar una visualización clara en el plano 2D.

### Uso de `DecisionBoundaryDisplay`

Dado que el conjunto de entrada es ahora bidimensional, se puede utilizar la herramienta `DecisionBoundaryDisplay` de `scikit-learn` para graficar automáticamente la frontera de decisión del modelo. Esta herramienta genera un fondo coloreado que indica la clase predicha por el modelo en cada región del espacio, y se superponen los puntos reales coloreados por su clase verdadera.

---



```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC, LinearSVC
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.utils import resample

# 1) Prepara datos 2D: sólo Delta y Alpha
X_arr = np.array(X)
y_arr = np.array(y)
X2 = X_arr[:, [3, 5]]  # Delta (índice 3), Alpha (índice 5)

# 2) Codifica etiquetas a enteros
le = LabelEncoder()
y_enc = le.fit_transform(y_arr)

# 3) División 70/30 estratificada
X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y_enc, test_size=0.3, random_state=42, stratify=y_enc
)

# 4) Submuestreo balanceado para RBF y para agilizar la visualización
max_por_clase = 300
X2_bal = []
y2_bal = []
for clase in np.unique(y2_train):
    idx = np.where(y2_train == clase)[0]
    n = min(len(idx), max_por_clase)
    sub_idx = resample(idx, replace=False, n_samples=n, random_state=42)
    X2_bal.append(X2_train[sub_idx])
    y2_bal.append(y2_train[sub_idx])
X2_bal = np.vstack(X2_bal)
y2_bal = np.concatenate(y2_bal)

# 5) Entrenar SVM Lineal (sobre TODO el training) y SVM RBF (sobre subset balanceado)
clf_lin_2d = LinearSVC(C=1, max_iter=5000, random_state=42).fit(X2_train, y2_train)
clf_rbf_2d = SVC(kernel='rbf', C=1, gamma='scale').fit(X2_bal, y2_bal)

# 6) Plot de fronteras con resolución reducida (grid_resolution=50)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Lineal
DecisionBoundaryDisplay.from_estimator(
    clf_lin_2d, X2_train, response_method='predict',
    xlabel='Delta', ylabel='Alpha', ax=axes[0],
    title='SVM Lineal (Delta vs Alpha)', grid_resolution=50
)
axes[0].scatter(X2_train[:, 0], X2_train[:, 1], c=y2_train,
                cmap='tab10', edgecolor='k', s=20)

# RBF
DecisionBoundaryDisplay.from_estimator(
    clf_rbf_2d, X2_bal, response_method='predict',
    xlabel='Delta', ylabel='Alpha', ax=axes[1],
    title='SVM RBF (Delta vs Alpha)', grid_resolution=50
)
axes[1].scatter(X2_bal[:, 0], X2_bal[:, 1], c=y2_bal,
                cmap='tab10', edgecolor='k', s=20)

plt.tight_layout()
plt.show()
```

    c:\Users\lucia\anaconda3\Lib\site-packages\sklearn\inspection\_plot\decision_boundary.py:191: UserWarning:
    
    The following kwargs were not used by contour: 'title'
    
    c:\Users\lucia\anaconda3\Lib\site-packages\sklearn\inspection\_plot\decision_boundary.py:191: UserWarning:
    
    The following kwargs were not used by contour: 'title'
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_21_1.png)
    


## Paso 4: Evaluación del Modelo y Comparación de Kernels

Para evaluar el rendimiento del modelo SVM en la clasificación de fases del sueño, se aplican las siguientes métricas:

- **Precisión**: proporción de predicciones correctas entre las positivas.
- **Recall**: proporción de verdaderos positivos detectados correctamente.
- **F1-score**: media armónica entre precisión y recall.
- **Matriz de confusión**: muestra visualmente los aciertos y errores por clase.


### Comparación de dos configuraciones de kernel

Se entrenaron y evaluaron dos versiones del modelo SVM:

#### 1. Kernel Lineal

- Asume que las clases son linealmente separables en el espacio de características.
- Requiere menos recursos computacionales.
- Puede ser insuficiente si las relaciones entre variables son no lineales.

#### 2. Kernel RBF (Radial Basis Function)

- Transforma el espacio de entrada para permitir separaciones no lineales.
- Suele adaptarse mejor a estructuras complejas en los datos.
- Es más flexible pero requiere ajustar parámetros como `C` y `γ` (implícito en `scikit-learn`).

---



```python
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Evaluación SVM Lineal
print("Evaluación SVM Lineal:\n")
print(classification_report(y_test, y_pred_linear, zero_division=0))

cm_lin = confusion_matrix(y_test, y_pred_linear, labels=clf_linear.classes_)
disp_lin = ConfusionMatrixDisplay(confusion_matrix=cm_lin,
                                  display_labels=clf_linear.classes_)
fig, ax = plt.subplots(figsize=(6,6))
disp_lin.plot(ax=ax, cmap='Blues')
ax.set_title("Matriz de Confusión – SVM Lineal")
plt.show()

# Evaluación SVM RBF
print("Evaluación SVM RBF:\n")
print(classification_report(y_test, y_pred_rbf, zero_division=0))

cm_rbf = confusion_matrix(y_test, y_pred_rbf, labels=clf_rbf.classes_)
disp_rbf = ConfusionMatrixDisplay(confusion_matrix=cm_rbf,
                                  display_labels=clf_rbf.classes_)
fig, ax = plt.subplots(figsize=(6,6))
disp_rbf.plot(ax=ax, cmap='Purples')
ax.set_title("Matriz de Confusión – SVM RBF")
plt.show()

```

    Evaluación SVM Lineal:
    
                  precision    recall  f1-score   support
    
     Desconocido       0.00      0.00      0.00         1
              N1       0.00      0.00      0.00       179
              N2       0.00      0.00      0.00       838
              N3       0.64      0.10      0.17       280
               R       0.00      0.00      0.00       308
               W       0.68      1.00      0.81      3402
    
        accuracy                           0.68      5008
       macro avg       0.22      0.18      0.16      5008
    weighted avg       0.50      0.68      0.56      5008
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_23_1.png)
    


    Evaluación SVM RBF:
    
                  precision    recall  f1-score   support
    
     Desconocido       0.00      0.00      0.00         1
              N1       0.00      0.00      0.00       179
              N2       0.38      0.55      0.45       838
              N3       0.09      0.95      0.17       280
               R       0.28      0.80      0.41       308
               W       0.99      0.02      0.04      3402
    
        accuracy                           0.21      5008
       macro avg       0.29      0.39      0.18      5008
    weighted avg       0.76      0.21      0.14      5008
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_23_3.png)
    


Tras entrenar y evaluar ambos kernels sobre los 6 pacientes, obtenemos:

| Modelo           | Accuracy | Precisión ponderada | Recall ponderado | F1-score ponderado |
|------------------|:--------:|:-------------------:|:----------------:|:------------------:|
| **SVM Lineal**   | 0.68     | 0.50                | 0.68             | 0.56               |
| **SVM RBF**      | 0.21     | 0.76                | 0.21             | 0.14               |

### Observaciones

1. **Desbalance de clases**  
   - La fase **W (Wake)** domina el conjunto (~68 %), por lo que un clasificador que prediga siempre “W” alcanzaría ~0.68 de accuracy.
   - El **SVM lineal** efectivamente aprende ese sesgo: logra 100 % de recall en W, pero no detecta ninguna otra fase.

2. **Kernel Lineal**  
   - **Alta recall** en W (1.00) y buena F1 en esa clase (0.81), pero **0.00** en casi todas las demás (N1, N2, R,…).
   - Es un comportamiento muy parecido a un clasificador “baseline” (todo W), lo que explica su 0.68 de accuracy.

3. **Kernel RBF**  
   - Mejora ligeramente la detección de **N2** (recall 0.55, F1 0.45) y **N3** (recall 0.95, F1 0.17),  
   - Pero a costa de **perder casi toda la capacidad** para “W” (recall 0.02) y “N1” (recall 0.00).  
   - Su **accuracy** total cae a 0.21 y el F1-score ponderado es muy bajo (0.14).


Ninguno de los dos kernels consigue una clasificación equilibrada de todas las fases:  
  - El **lineal** degenera en un “baseline” de predecir siempre vigilia.  
  - El **RBF**, al submuestrear para entrenar rápido, acaba sobreajustándose a fases minoritarias y falla en la mayoría dominante.

 --- 


## Mejoras basadas en las prácticas

Para mejorar la clasificación, añadiremos:

1. **Características Extendidas con Wavelets**  
   Extraemos energías de los coeficientes de una descomposición **DWT** (db4, nivel 4) para captar información tiempo-frecuencia más rica.

2. **Clasificadores Alternativos**  
   Además de los SVM, entrenaremos:
   - **Árbol de Decisión** (`DecisionTreeClassifier`)
   - **k-NN** (`KNeighborsClassifier`)
   - **Random Forest** (`RandomForestClassifier`)

Evaluaremos cada uno con las mismas métricas (classification report y matriz de confusión) para comparar su rendimiento.


```python
import numpy as np
import pywt
from scipy.signal import welch
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# 1) Recalculamos X_ext y y_ext con wavelets
X_ext = []
y_ext = []

fs = pacientes[0]["fs"]
epoch_s = 30
samples_per_epoch = fs * epoch_s
sleep_stage_map = {
    "Sleep stage W": "W",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",
    "Sleep stage R": "R"
}

for paciente in pacientes:
    eeg = paciente["eeg_limpio"]
    t_onset, duraciones, etiquetas = paciente["annotations"]
    # reconstruir ann_labels
    ann = []
    for lbl, dur in zip(etiquetas, duraciones):
        try: lab = lbl.decode()
        except: lab = str(lbl)
        if lab.startswith("Sleep stage"):
            ann += [lab]*int(float(dur)/epoch_s)
    n_epochs = min(len(eeg)//samples_per_epoch, len(ann))
    for ep in range(n_epochs):
        seg = eeg[ep*samples_per_epoch:(ep+1)*samples_per_epoch]
        # características originales
        m   = np.mean(seg)
        sd  = np.std(seg)
        eng = np.sum(seg**2)
        freqs, psd = welch(seg, fs=fs, nperseg=512)
        def banda(fmin, fmax):
            idx = (freqs>=fmin)&(freqs<=fmax)
            return np.trapz(psd[idx], freqs[idx])
        dlt = banda(0.5,4)
        tht = banda(4,8)
        alp = banda(8,13)
        bet = banda(13,30)
        orig_feats = [m, sd, eng, dlt, tht, alp, bet]
        # características wavelet (nivel 4, 'db4')
        coeffs = pywt.wavedec(seg, 'db4', level=4)
        wv_energies = [np.sum(c**2) for c in coeffs]  # [A4, D4, D3, D2, D1]
        X_ext.append(orig_feats + wv_energies)
        y_ext.append(sleep_stage_map.get(ann[ep], "Desconocido"))

X_ext = np.array(X_ext)
y_ext = np.array(y_ext)

# 2) División 70/30 estratificada
X_tr, X_te, y_tr, y_te = train_test_split(
    X_ext, y_ext, test_size=0.3, random_state=42, stratify=y_ext
)

# 3) Entrenar clasificadores
models = {
    "Árbol de Decisión": DecisionTreeClassifier(max_depth=5, random_state=42),
    "k-NN (k=5)":           KNeighborsClassifier(n_neighbors=5),
    "Random Forest":        RandomForestClassifier(n_estimators=100, random_state=42)
}

preds = {}
for name, clf in models.items():
    clf.fit(X_tr, y_tr)
    preds[name] = clf.predict(X_te)
    print(f"Modelo entrenado: {name}")

# 4) Evaluación
for name, y_pr in preds.items():
    print(f"\nEvaluación {name}:\n")
    print(classification_report(y_te, y_pr, zero_division=0))
    cm = confusion_matrix(y_te, y_pr, labels=models[name].classes_)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=models[name].classes_)
    fig, ax = plt.subplots(figsize=(5,5))
    disp.plot(ax=ax, cmap='Oranges' if name=="Random Forest" else 'Greens')
    ax.set_title(f"Matriz de Confusión – {name}")
    plt.show()
```

    Modelo entrenado: Árbol de Decisión
    Modelo entrenado: k-NN (k=5)
    Modelo entrenado: Random Forest
    
    Evaluación Árbol de Decisión:
    
                  precision    recall  f1-score   support
    
     Desconocido       0.00      0.00      0.00         1
              N1       0.41      0.20      0.27       179
              N2       0.83      0.87      0.85       838
              N3       0.88      0.63      0.73       280
               R       0.66      0.71      0.68       308
               W       0.95      0.98      0.97      3402
    
        accuracy                           0.90      5008
       macro avg       0.62      0.57      0.58      5008
    weighted avg       0.89      0.90      0.89      5008
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_26_1.png)
    


    
    Evaluación k-NN (k=5):
    
                  precision    recall  f1-score   support
    
     Desconocido       0.00      0.00      0.00         1
              N1       0.38      0.30      0.33       179
              N2       0.71      0.73      0.72       838
              N3       0.36      0.14      0.20       280
               R       0.54      0.46      0.50       308
               W       0.87      0.93      0.90      3402
    
        accuracy                           0.80      5008
       macro avg       0.48      0.43      0.44      5008
    weighted avg       0.78      0.80      0.79      5008
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_26_3.png)
    


    
    Evaluación Random Forest:
    
                  precision    recall  f1-score   support
    
     Desconocido       0.00      0.00      0.00         1
              N1       0.57      0.36      0.44       179
              N2       0.89      0.92      0.90       838
              N3       0.93      0.87      0.90       280
               R       0.76      0.76      0.76       308
               W       0.97      0.99      0.98      3402
    
        accuracy                           0.93      5008
       macro avg       0.69      0.65      0.66      5008
    weighted avg       0.93      0.93      0.93      5008
    



    
![png](ProyectoNeuro_LuciaTejedorDeLaCruz_1_files/ProyectoNeuro_LuciaTejedorDeLaCruz_1_26_5.png)
    


## Conclusiones de los clasificadores alternativos

A continuación se resumen los resultados cuantitativos de los tres nuevos modelos sobre el conjunto de prueba (30 % de los datos, ≈ 5 008 épocas):

| Modelo               | Accuracy | Macro-avg Precision | Macro-avg Recall | Macro-avg F1  | Weighted-avg Precision | Weighted-avg Recall | Weighted-avg F1 |
|----------------------|:--------:|:-------------------:|:----------------:|:------------:|:----------------------:|:-------------------:|:---------------:|
| Árbol de Decisión    |  0.90    |       0.62          |      0.57        |    0.58      |        0.89            |       0.90          |     0.89        |
| k-NN (k=5)           |  0.80    |       0.48          |      0.43        |    0.44      |        0.78            |       0.80          |     0.79        |
| **Random Forest**    |  **0.93**|       0.69          |      0.65        |    0.66      |        0.93            |       0.93          |     0.93        |

### Observaciones por modelo

1. **Árbol de Decisión**  
   - Muy rápido de entrenar y evaluar, alcanza un 90 % de accuracy.  
   - Detecta bien las clases mayoritarias (N2 y W) y también N3 y R.  
   - Tiene más dificultades con **N1** (recall 0.20, F1 0.27), por su escasa representación.

2. **k-NN (k=5)**  
   - Performance intermedia (80 % accuracy).  
   - Buen recall en N2 y W, pero falla en N3 y N1, reflejando la sensibilidad a la densidad de muestras.  
   - Menos estable para fases menores; precisión y recall caen en clases con pocos ejemplos.

3. **Random Forest**  
   - **Mejor resultado global**: 93 % accuracy, F1 ponderado 0.93.  
   - Altísima detección de N2 (recall 0.92) y N3 (0.87), muy buena en W (0.99) y razonable en R (0.76) y N1 (0.36).  
   - Su naturaleza de ensemble reduce el sesgo de las clases dominantes y mejora la generalización.

### Conclusión general

- **Random Forest** es el modelo más robusto para discriminar todas las fases del sueño en este dataset de 6 pacientes, superando tanto al **Árbol de Decisión** como a **k-NN** y a los SVM anteriores.  
- La **fase N1** sigue siendo la más difícil de clasificar debido a su baja frecuencia en los datos – todas las técnicas muestran recall limitado para N1.  

