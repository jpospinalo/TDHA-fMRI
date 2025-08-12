# TDHA-fMRI
TDHA-fMRI using CNN



## Datasets
- Download datasets: https://www.nitrc.org/frs/?group_id=383


## N Samples

n samples:

-   https://fcon_1000.projects.nitrc.org/indi/adhd200/

## DATOS PROCESADOS

**FUENTE:** [NITRC](https://www.nitrc.org/frs/?group_id=383)  
**DESCRIPCIÓN:** Señal BOLD extraída de ADHD200 preprocesados con Pipeline ATHENEA.

| SITIO       | REGISTROS | TDAH | CONTROL |
|-------------|-----------|------|---------|
| NYU         | 177       | 90   | 87      |
| NeuroIMAGE  | 39        | 17   | 22      |
| KKI         | 78        | 20   | 58      |
| OHSU        | 66        | 28   | 38      |
| PEKING      | 183       | 74   | 109     |
| **TOTAL**   | **543**   | **229** | **314** |



# __NYU - Hold-Out Validation__

| __rois__          | __Iteraciones__ | __Accuracy promedio__ | __Desviación estándar__ | __Rango resultados__ |
|---------------|-------------------|-------------------|---------------------|------------------|
| 18            | 20                | 0.658             | 0.077               | 0.472 – 0.806    |
| 39            | 20                | 0.544             | 0.056               | 0.500 – 0.694    |
| 116           | 20                | 0.542             | 0.073               | 0.472 – 0.722    |
| 20-selected   | 20                | 0.618             | 0.072               | 0.528 – 0.750    |
| 116-selected  | 20                | 0.601             | 0.070               | 0.361 – 0.667    |
