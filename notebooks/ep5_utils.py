"""Utilidades compartidas de la EP5 (AID-2504). Los dos notebooks importan este módulo."""
import os, re, json
from pyspark.sql import SparkSession, functions as F

def _detectar_base():
    for c in ("work/outputs", "outputs", "../work/outputs", "../outputs"):
        if os.path.isdir(os.path.join(c, "silver_delta")):
            return c
    return "work/outputs"


BASE = os.environ.get("EP5_BASE") or _detectar_base()
SILVER_PATH = os.environ.get("EP5_SILVER", f"{BASE}/silver_delta")
FORMATO = os.environ.get("EP5_FORMATO", "delta")          # "delta" (proyecto) o "parquet"
MODEL_PATH = f"{BASE}/pipeline_modelo_final"
PRED_PATH = f"{BASE}/gold_predicciones_delta"
FIGS = f"{BASE}/ep5_figs"
EDA_JSON = f"{BASE}/ep5_eda_resumen.json"
MET_JSON = f"{BASE}/ep5_metricas.json"
SEED = 42
FRACCION = float(os.environ.get("EP5_FRACCION", "0.25"))  # fracción de Silver usada (7.7M filas -> ~1.9M)
UMBRAL_SEVERO = 3                                           # label = 1 si Severity >= 3

# nombre lógico: (claves normalizadas, mínimo físico, máximo físico). Fuera de rango -> NULL -> Imputer
NUMERICAS = {
    "temperatura":   (("temperaturef", "temperature"), -60, 135),
    "humedad":       (("humidity",), 0, 100),
    "presion":       (("pressurein", "pressure"), 15, 35),
    "visibilidad":   (("visibilitymi", "visibility"), 0, 100),
    "viento":        (("windspeedmph", "windspeed"), 0, 120),
    "precipitacion": (("precipitationin", "precipitation"), 0, 10),
    "lat":           (("startlat",), None, None),
    "lng":           (("startlng",), None, None),
}
BOOLEANAS = ["amenity", "bump", "crossing", "giveway", "junction", "noexit", "railway",
             "roundabout", "station", "stop", "trafficcalming", "trafficsignal", "turningloop"]
CATEGORICAS = {"estado": ("state",), "dia_noche": ("sunrisesunset",)}
TEMPORALES = ["t_hora", "t_dia_semana", "t_mes", "t_es_fin_semana"]  # prefijo t_ evita choques con columnas del Silver


def get_spark(app="EP5"):
    b = (SparkSession.builder.appName(app).master("local[*]")
         .config("spark.driver.memory", os.environ.get("EP5_MEM", "6g"))
         .config("spark.sql.shuffle.partitions", "64")
         .config("spark.sql.session.timeZone", "UTC"))
    try:
        from delta import configure_spark_with_delta_pip
        b = (b.config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
              .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog"))
        return configure_spark_with_delta_pip(b).getOrCreate()
    except ImportError:
        return b.getOrCreate()


def _n(c):
    return re.sub(r"[^a-z0-9]", "", c.lower())


def find_col(cols, *keys):
    """Busca una columna por nombre normalizado (ignora mayúsculas, paréntesis y guiones bajos)."""
    idx = {_n(c): c for c in cols}
    for k in keys:
        if k in idx:
            return idx[k]
    for k in keys:
        for n, c in idx.items():
            if n.startswith(k):
                return c
    return None


def resolver(cols):
    """Mapea nombres lógicos -> nombres reales del Silver. Reporta lo que no encuentre."""
    m, faltan = {}, []
    m["severidad"] = find_col(cols, "severity")
    m["tiempo"] = find_col(cols, "starttime")
    m["id"] = find_col(cols, "id")
    for k, (claves, _, _) in NUMERICAS.items():
        m[k] = find_col(cols, *claves)
    for b in BOOLEANAS:
        m[b] = find_col(cols, b)
    for k, claves in CATEGORICAS.items():
        m[k] = find_col(cols, *claves)
    faltan = [k for k, v in m.items() if v is None]
    for k in ("severidad", "tiempo"):
        if m[k] is None:
            raise ValueError(f"No se encontró la columna obligatoria '{k}' en el Silver: {cols}")
    return {k: v for k, v in m.items() if v is not None}, faltan


def nombres_features(m, excluir=()):
    """Listas de columnas de features (nombres ya transformados por el SQLTransformer)."""
    num = [f"n_{k}" for k in NUMERICAS if k in m and k not in excluir]
    boo = [f"b_{b}" for b in BOOLEANAS if b in m and b not in excluir]
    cat = [f"c_{k}" for k in CATEGORICAS if k in m and k not in excluir]
    return num, boo, cat


def sql_features(m):
    """Ingeniería de features dentro del Pipeline (así el modelo funciona directo sobre Silver)."""
    ts = f"CAST(`{m['tiempo']}` AS TIMESTAMP)"
    p = ["*",
         f"COALESCE(HOUR({ts}), -1) AS t_hora",
         f"COALESCE(DAYOFWEEK({ts}), -1) AS t_dia_semana",
         f"COALESCE(MONTH({ts}), -1) AS t_mes",
         f"CASE WHEN DAYOFWEEK({ts}) IN (1, 7) THEN 1 ELSE 0 END AS t_es_fin_semana"]
    for k, (_, lo, hi) in NUMERICAS.items():
        if k in m:
            e = f"CAST(`{m[k]}` AS DOUBLE)"
            if lo is not None:
                e = f"CASE WHEN {e} < {lo} OR {e} > {hi} THEN NULL ELSE {e} END"
            p.append(f"{e} AS n_{k}")
    for b in BOOLEANAS:
        if b in m:
            p.append(f"CASE WHEN LOWER(CAST(`{m[b]}` AS STRING)) IN ('true','1') THEN 1.0 ELSE 0.0 END AS b_{b}")
    for k in CATEGORICAS:
        if k in m:
            p.append(f"COALESCE(CAST(`{m[k]}` AS STRING), 'NA') AS c_{k}")
    return "SELECT " + ", ".join(p) + " FROM __THIS__"


def build_pipeline(m, excluir=(), num_trees=60, max_depth=10):
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import SQLTransformer, StringIndexer, Imputer, VectorAssembler
    from pyspark.ml.classification import RandomForestClassifier
    num, boo, cat = nombres_features(m, excluir)
    stages = [
        SQLTransformer(statement=sql_features(m)),
        StringIndexer(inputCols=cat, outputCols=[f"{c}_idx" for c in cat], handleInvalid="keep"),
        Imputer(inputCols=num, outputCols=[f"i_{c[2:]}" for c in num], strategy="median"),
        VectorAssembler(inputCols=[f"i_{c[2:]}" for c in num] + TEMPORALES + boo + [f"{c}_idx" for c in cat],
                        outputCol="features", handleInvalid="keep"),
        RandomForestClassifier(labelCol="label", featuresCol="features", weightCol="peso",
                               numTrees=num_trees, maxDepth=max_depth, maxBins=64,
                               subsamplingRate=0.8, seed=SEED),
    ]
    return Pipeline(stages=stages)


def cargar_silver(spark):
    return spark.read.format(FORMATO).load(SILVER_PATH)


def guardar_json(ruta, d):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2, default=float)


def leer_json(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)
