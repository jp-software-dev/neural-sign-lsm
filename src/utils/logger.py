import logging
import os 
from src.config.settings import LOGS_DIR

def setup_logger():
    # Crea la carpeta de logs si todavía no existe
    if not os.path.exists(LOGS_DIR):
        os.makedirs(LOGS_DIR) 

    # Ruta del archivo donde se guardan los errores
    log_file_path = os.path.join(LOGS_DIR, "app_errors.log")

    # Solo se registran mensajes de nivel ERROR o superior, con fecha y hora
    logging.basicConfig(
        filename=log_file_path,
        level=logging.ERROR,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Logger con nombre propio para distinguirlo de los de otras librerías
    return logging.getLogger("NeuralSignLogger")

# Instancia compartida que usan los demás módulos
app_logger = setup_logger()