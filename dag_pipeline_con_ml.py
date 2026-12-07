"""
DAG EP5 (Práctica 6.3) — pipeline ELT de la EP4 + task `predecir_gold`.

* Reutiliza las tasks y dependencias del DAG de la EP4 (dag_pipeline_elt_completo.py, que debe estar en dags/).
* Añade `predecir_gold`: CARGA el PipelineModel serializado (no re-entrena), lo aplica sobre Silver Delta
  y guarda las predicciones en Gold Delta.
Flujo: transformar_silver >> [agregar_gold, predecir_gold, ...] >> notificar_exito
"""
import importlib
import logging
import os
import re
import time
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator

log = logging.getLogger(__name__)

EP4_MODULE = "dag_pipeline_elt_completo"
BASE = os.environ.get("EP5_BASE", "work/outputs")
MODEL_PATH = f"{BASE}/pipeline_modelo_final"
SILVER_PATH = f"{BASE}/silver_delta"
PRED_PATH = f"{BASE}/gold_predicciones_delta"


def _n(c):
    return re.sub(r"[^a-z0-9]", "", c.lower())


def predecir_gold(**context):
    """Carga el modelo serializado -> transform sobre Silver -> Gold Delta (sin fit)."""
    t0 = time.time()
    log.info("[predecir_gold] inicio %s", datetime.now().isoformat(timespec="seconds"))
    from pyspark.ml import PipelineModel
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import SparkSession, functions as F

    builder = (SparkSession.builder.appName("Predicciones-Gold").master("local[*]")
               .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
               .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog"))
    try:
        from delta import configure_spark_with_delta_pip
        spark = configure_spark_with_delta_pip(builder).getOrCreate()
    except ImportError:
        spark = builder.getOrCreate()
    try:
        modelo = PipelineModel.load(MODEL_PATH)                      # <- carga, NO entrena
        df_silver = spark.read.format("delta").load(SILVER_PATH)
        preds = modelo.transform(df_silver)

        claves = [c for c in df_silver.columns if _n(c) in ("id", "severity", "state", "starttime")]
        salida = preds.select(
            *claves,
            F.col("prediction").cast("int").alias("pred_severo"),
            vector_to_array("probability")[1].alias("prob_severo"),
            F.current_timestamp().alias("fecha_prediccion"),
        )
        (salida.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(PRED_PATH))

        gold = spark.read.format("delta").load(PRED_PATH)
        n = gold.count()
        n_alertas = gold.where("pred_severo = 1").count()
    finally:
        spark.stop()

    seg = round(time.time() - t0, 1)
    log.info("[predecir_gold] fin: %s predicciones, %s alertas 'severo', %s s", n, n_alertas, seg)
    return {"n_predicciones": n, "n_alertas_severo": n_alertas, "tiempo_procesamiento": seg}


def _cargar_dag_ep4():
    mod = importlib.import_module(EP4_MODULE)
    for v in vars(mod).values():
        if isinstance(v, DAG):
            return v
    raise RuntimeError(f"No se encontró un objeto DAG en {EP4_MODULE}.py")


ep4 = _cargar_dag_ep4()

with DAG(
    dag_id="pipeline_elt_con_ml",
    description="Pipeline ELT EP4 + predicción con modelo MLlib (EP5)",
    default_args=ep4.default_args,
    start_date=ep4.start_date or datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["EP5", "mllib"],
) as dag:
    nuevas = {}
    for t in ep4.tasks:                                     # copia las tasks de la EP4 tal cual
        if isinstance(t, BranchPythonOperator):
            op = BranchPythonOperator(task_id=t.task_id, python_callable=t.python_callable,
                                      op_args=t.op_args, op_kwargs=t.op_kwargs,
                                      retries=t.retries, retry_delay=t.retry_delay)
        elif isinstance(t, PythonOperator):
            op = PythonOperator(task_id=t.task_id, python_callable=t.python_callable,
                                op_args=t.op_args, op_kwargs=t.op_kwargs,
                                trigger_rule=t.trigger_rule, retries=t.retries, retry_delay=t.retry_delay)
        elif isinstance(t, EmptyOperator):
            op = EmptyOperator(task_id=t.task_id, trigger_rule=t.trigger_rule)
        else:  # no copiar en silencio un operador desconocido: avisar
            raise RuntimeError(f"Task '{t.task_id}' de tipo {type(t).__name__} no soportado al copiar el DAG de la EP4. "
                               "Usa el método de pegar predecir_gold directamente en una copia de tu DAG de la EP4.")
        nuevas[t.task_id] = op
    for t in ep4.tasks:                                     # copia las dependencias
        for d in t.downstream_task_ids:
            nuevas[t.task_id] >> nuevas[d]

    predecir_task = PythonOperator(
        task_id="predecir_gold",
        python_callable=predecir_gold,
        retries=2,
        retry_delay=timedelta(minutes=5),
    )
    # transformar_silver >> [agregar_gold, predecir_gold] >> notificar_exito
    nuevas["transformar_silver"] >> predecir_task >> nuevas["notificar_exito"]
