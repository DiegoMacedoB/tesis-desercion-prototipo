// Todas las llamadas al backend en un solo lugar.
async function pedir(url, opciones) {
  const r = await fetch(url, opciones)
  if (!r.ok) throw new Error(`Error ${r.status}: ${await r.text()}`)
  return r.json()
}

export const api = {
  info: () => pedir('/api/info'),
  estudiantes: (soloRiesgo) => pedir(`/api/estudiantes?solo_riesgo=${soloRiesgo}&limite=1000`),
  estudiante: (id) => pedir(`/api/estudiantes/${id}`),
  escenarios: (id) => pedir(`/api/estudiantes/${id}/escenarios`),
  simular: (registro, valores) =>
    pedir('/api/simular', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ registro, valores }),
    }),
}
