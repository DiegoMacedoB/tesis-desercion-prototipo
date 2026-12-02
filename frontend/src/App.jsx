import { useEffect, useState } from 'react'
import { api } from './api.js'

const pct = (x) => `${(x * 100).toFixed(1)} %`
const num = (x) => (x === null || x === undefined ? '—' : Number(x).toLocaleString('es-PE', { maximumFractionDigits: 1 }))

export default function App() {
  const [info, setInfo] = useState(null)
  const [lista, setLista] = useState([])
  const [soloRiesgo, setSoloRiesgo] = useState(true)
  const [buscar, setBuscar] = useState('')
  const [sel, setSel] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => { api.info().then(setInfo).catch((e) => setError(e.message)) }, [])
  useEffect(() => { api.estudiantes(soloRiesgo).then(setLista).catch((e) => setError(e.message)) }, [soloRiesgo])

  const filtrados = lista.filter((e) => String(e.registro).includes(buscar.trim()))

  return (
    <div className="app">
      <header>
        <div>
          <h1>Riesgo de abandono estudiantil</h1>
          <p>Prototipo de tesis · datos UPV 2022 · alerta al 31/12/2022</p>
        </div>
        {info && (
          <div className="kpis">
            <span>ROC-AUC <b>{info.metricas['ROC-AUC'].toFixed(3)}</b></span>
            <span>Recall <b>{info.metricas.Recall.toFixed(2)}</b></span>
            <span>Umbral de alerta <b>{pct(info.umbral)}</b></span>
          </div>
        )}
      </header>

      {error && <div className="error">No se pudo conectar con el backend. ¿Está corriendo en el puerto 8000? ({error})</div>}

      <div className="layout">
        <aside>
          <h3>Estudiantes</h3>
          <label className="check">
            <input type="checkbox" checked={soloRiesgo} onChange={(e) => setSoloRiesgo(e.target.checked)} />
            Solo con alerta
          </label>
          <input className="buscar" placeholder="Buscar registro…" value={buscar} onChange={(e) => setBuscar(e.target.value)} />
          <ul>
            {filtrados.map((e) => (
              <li key={e.registro} className={sel === e.registro ? 'activo' : ''} onClick={() => setSel(e.registro)}>
                <span>Registro {e.registro}</span>
                <span className={`chip ${info && e.riesgo >= info.umbral ? 'alto' : 'bajo'}`}>{pct(e.riesgo)}</span>
              </li>
            ))}
          </ul>
          <small>{filtrados.length} estudiantes de prueba (anonimizados)</small>
        </aside>

        <main>
          {sel === null ? (
            <div className="vacio">Elige un estudiante de la lista para ver su riesgo, por qué y qué escenarios lo reducen.</div>
          ) : (
            <Ficha key={sel} id={sel} />
          )}
          {info && <p className="aviso">⚠ {info.aviso}</p>}
        </main>
      </div>
    </div>
  )
}

function Ficha({ id }) {
  const [e, setE] = useState(null)
  const [esc, setEsc] = useState(null)
  useEffect(() => {
    api.estudiante(id).then(setE)
    api.escenarios(id).then(setEsc)
  }, [id])
  if (!e) return <div className="vacio">Cargando…</div>
  return (
    <>
      <Riesgo e={e} />
      <Explicacion items={e.explicacion} />
      <Escenarios data={esc} />
      <Simulador e={e} />
    </>
  )
}

function Riesgo({ e }) {
  return (
    <section className="card riesgo">
      <div>
        <h2>Registro {e.registro}</h2>
        <div className={`grande ${e.alerta ? 'alto' : 'bajo'}`}>{pct(e.riesgo)}</div>
        <div className={`badge ${e.alerta ? 'alto' : 'bajo'}`}>{e.alerta ? 'ALERTA: contactar al estudiante' : 'Sin alerta'}</div>
      </div>
      <div className="barra-wrap">
        <Barra valor={e.riesgo} umbral={e.umbral} />
        <p>Probabilidad calibrada de abandono. La alerta se activa desde {pct(e.umbral)}.</p>
        <p className="tenue">Dato real (solo para validar el prototipo): {e.abandono_real ? 'abandonó' : 'no abandonó'}</p>
      </div>
    </section>
  )
}

function Barra({ valor, umbral }) {
  return (
    <div className="barra">
      <div className="relleno" style={{ width: `${Math.min(valor, 1) * 100}%` }} />
      <div className="marca" style={{ left: `${umbral * 100}%` }} title="Umbral de alerta" />
    </div>
  )
}

function Explicacion({ items }) {
  const max = Math.max(...items.map((i) => Math.abs(i.aporte)), 0.01)
  return (
    <section className="card">
      <h3>¿Por qué este riesgo? (SHAP)</h3>
      <p className="tenue">Rojo: empuja el riesgo hacia arriba · Verde: lo baja. Explica al modelo, no las causas del abandono.</p>
      {items.map((i) => (
        <div className="shap" key={i.variable}>
          <div className="shap-nombre">
            {i.nombre} {i.intervenible && <span className="tag">modificable</span>}
            <span className="tenue"> · valor: {typeof i.valor === 'number' ? num(i.valor) : i.valor ?? 'sin dato'}</span>
          </div>
          <div className="shap-barra">
            <div className={i.aporte > 0 ? 'sube' : 'baja'} style={{ width: `${(Math.abs(i.aporte) / max) * 100}%` }} />
          </div>
        </div>
      ))}
    </section>
  )
}

function Escenarios({ data }) {
  if (!data) return <section className="card">Calculando escenarios…</section>
  const esquemas = Object.entries(data.mejor_por_esquema)
  return (
    <section className="card">
      <h3>Escenarios sugeridos</h3>
      <p className="tenue">Cada actividad del aula virtual sube hasta el nivel que ya alcanza 1 de cada 4 estudiantes (P75).</p>
      <table>
        <thead>
          <tr><th>Escenario</th><th>Cambio</th><th>Riesgo nuevo</th><th>Reducción</th></tr>
        </thead>
        <tbody>
          {data.escenarios.map((s) => (
            <tr key={s.escenario} className={s.valido ? '' : 'invalido'}>
              <td>{s.escenario}</td>
              <td>{s.valido ? s.cambios.map((c) => `${c.nombre}: ${num(c.de)} → ${num(c.a)}`).join(' · ') : `No aplica: ${s.motivo}`}</td>
              <td>{s.valido ? pct(s.riesgo_nuevo) : '—'}</td>
              <td className={s.valido && s.delta_pp > 0 ? 'verde' : ''}>{s.valido ? `${s.delta_pp > 0 ? '−' : '+'}${Math.abs(s.delta_pp).toFixed(1)} pp` : '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {esquemas.length > 0 && (
        <div className="prioridad">
          <b>Escenario prioritario según los criterios de ponderación:</b>
          <ul>{esquemas.map(([k, v]) => <li key={k}>{k}: {v}</li>)}</ul>
          <span className={`badge ${data.prioridad_estable ? 'bajo' : 'medio'}`}>
            {data.prioridad_estable ? 'Prioridad estable: el mismo en todos los criterios' : 'Prioridad inestable: depende del criterio elegido'}
          </span>
        </div>
      )}
    </section>
  )
}

function Simulador({ e }) {
  const inicial = Object.fromEntries(e.intervenibles.map((v) => [v.variable, v.actual ?? v.min]))
  const [valores, setValores] = useState(inicial)
  const [res, setRes] = useState(null)

  const simular = () => api.simular(e.registro, valores).then(setRes)
  const reiniciar = () => { setValores(inicial); setRes(null) }

  return (
    <section className="card">
      <h3>Simulador: ¿y si cambia su actividad en el aula virtual?</h3>
      {e.intervenibles.map((v) => (
        <div className="slider" key={v.variable}>
          <label>
            {v.nombre}: <b>{num(valores[v.variable])}</b>
            <span className="tenue"> (actual {num(v.actual)} · P75 {num(v.p75)})</span>
          </label>
          <input type="range" min={v.min} max={Math.round(v.max)} step="1" value={valores[v.variable]}
            onChange={(ev) => setValores({ ...valores, [v.variable]: Number(ev.target.value) })} />
        </div>
      ))}
      <div className="botones">
        <button onClick={simular}>Simular</button>
        <button className="sec" onClick={reiniciar}>Volver a los valores reales</button>
      </div>
      {res && (
        <div className="resultado">
          <span>{pct(res.riesgo_base)} → <b>{pct(res.riesgo_nuevo)}</b></span>
          <span className={Math.abs(res.delta_pp) < 0.05 ? '' : res.delta_pp > 0 ? 'verde' : 'rojo'}>
            {Math.abs(res.delta_pp) < 0.05 ? 'sin cambio' : res.delta_pp > 0 ? `baja ${res.delta_pp.toFixed(1)} pp` : `sube ${Math.abs(res.delta_pp).toFixed(1)} pp`}
          </span>
          <span className={`badge ${res.alerta ? 'alto' : 'bajo'}`}>{res.alerta ? 'Sigue con alerta' : 'Sale de la alerta'}</span>
          {res.avisos.map((a) => <p className="tenue" key={a}>• {a}</p>)}
        </div>
      )}
    </section>
  )
}
