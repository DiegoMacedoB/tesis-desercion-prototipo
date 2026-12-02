# Prototipo de riesgo de abandono estudiantil (UPV, datos de 2022)

Este prototipo es una interfaz web para consultar el modelo que se validó en el notebook v7 (`modelo_tesis_v7.joblib`, huella SHA-256 `83fec15a…aff4`). Al arrancar, el servidor revisa la huella del archivo; si no coincide con la del modelo validado, no inicia.

## Qué se puede hacer

- Ver la lista de los 4,082 estudiantes de prueba (anonimizados), ordenados de mayor a menor riesgo. Hay un filtro para quedarse solo con los 766 que superan el umbral de alerta.
- Consultar el riesgo calibrado de cada estudiante y si pasa el umbral de alerta (11.9 %).
- Ver las 8 variables que más pesan en su riesgo según SHAP, con una marca en las que sí se pueden modificar.
- Revisar los escenarios sugeridos. Siguen las reglas del notebook: las variables suben hasta el percentil 75, se mantienen dentro del rango P1–P99, cada combinación necesita al menos 20 casos de respaldo y la prioridad se calcula con cuatro esquemas de pesos. También se indica si esa prioridad cambia según el esquema.
- Probar el simulador libre, que permite mover las 4 actividades del aula virtual y ver cómo cambia el riesgo.

La pantalla recuerda siempre que los escenarios muestran cómo responde el modelo, no un efecto real.

## Cómo ejecutarlo

Solo hace falta tener instalado **Python 3.13**. La interfaz ya está compilada, así que no se necesita Node.

- En Windows, doble clic en `iniciar.bat`.
- En Mac o Linux, en una terminal: `./iniciar.sh`.

La primera vez se instalan las librerías y puede tardar unos minutos. Después se abre sola en http://localhost:8000. Para cerrarlo, cierra la ventana negra o pulsa Ctrl+C.

## Si quieres cambiar la interfaz

Esto es opcional y requiere Node.js 18 o superior. Se usan dos terminales:

```bash
# Terminal 1: servidor
cd backend
venv\Scripts\activate          # en Mac/Linux: source venv/bin/activate
uvicorn app:app --reload --port 8000

# Terminal 2: interfaz con recarga automática
cd frontend
npm install
npm run dev                    # abre http://localhost:5173
```

Al terminar, `npm run build` actualiza la carpeta `frontend/dist`, que es la que usa `iniciar.bat`.

## Estructura de carpetas

```
prototipo_tesis/
├── iniciar.bat / iniciar.sh      para ejecutarlo
├── backend/
│   ├── app.py                    servidor FastAPI (modelo, SHAP, escenarios, simulador)
│   ├── requirements.txt          mismas versiones que el notebook
│   └── modelo/
│       ├── modelo_tesis_v7.joblib
│       ├── modelo_tesis_v7.sha256
│       └── casos_prueba_v7.csv   los 4,082 estudiantes de prueba
└── frontend/
    ├── src/App.jsx               toda la interfaz (React)
    ├── src/api.js                llamadas al servidor
    ├── src/styles.css
    └── dist/                     interfaz ya compilada
```

## Rutas de la API

| Ruta | Devuelve |
|---|---|
| `GET /api/info` | Métricas de prueba, umbral, SHA-256 y variables modificables |
| `GET /api/estudiantes?solo_riesgo=true` | Lista de estudiantes con su riesgo |
| `GET /api/estudiantes/{registro}` | Riesgo, alerta y explicación SHAP |
| `GET /api/estudiantes/{registro}/escenarios` | Los 5 escenarios con validez, ΔR, prioridad y estabilidad |
| `POST /api/simular` | Nuevo riesgo con los valores indicados |

La documentación interactiva está en http://localhost:8000/docs.

## Comprobaciones hechas

- Las probabilidades de los 4,082 casos coinciden con las del notebook (diferencia máxima de 1.3e-7).
- El caso 3699 pasa de 80.3 % a 72.7 % al subir las pruebas en línea a 9 (−7.6 puntos porcentuales), igual que en el artículo.
- Un detalle técnico: en el entrenamiento las categorías vacías llegaron como `None` y no como `NaN`. La función `preparar()` lo replica. Sin eso, el riesgo de 276 estudiantes cambiaría.