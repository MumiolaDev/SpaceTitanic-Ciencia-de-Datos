"""
Regenera submission.csv y la envía a la competencia Spaceship Titanic de Kaggle,
luego imprime el score real (leaderboard público) de todos los envíos.

Requiere:
- `pip install kaggle` (ver requirements.txt)
- Credenciales de la API de Kaggle configuradas: variable de entorno
  KAGGLE_API_TOKEN, o el token guardado en ~/.kaggle/access_token
  (generar en https://www.kaggle.com/settings/api).
- Haber aceptado las reglas de la competencia en
  https://www.kaggle.com/competitions/spaceship-titanic/rules
  (si no, la API responde 403 Forbidden al enviar).

Uso:
    python scripts/submit_kaggle.py -m "mensaje descriptivo del intento"
    python scripts/submit_kaggle.py --no-regenerar   # usa el submission.csv ya existente
"""
import argparse
import subprocess
import sys
from pathlib import Path

COMPETENCIA = 'spaceship-titanic'
RAIZ = Path(__file__).resolve().parent.parent


def regenerar_submission():
    print('Regenerando submission.csv desde el pipeline entrenado...')
    subprocess.run([sys.executable, str(RAIZ / 'generar_submission.py')], check=True, cwd=RAIZ)


def enviar(mensaje: str):
    print(f'Enviando a Kaggle ({COMPETENCIA})...')
    subprocess.run(
        ['kaggle', 'competitions', 'submit', '-c', COMPETENCIA, '-f', 'submission.csv', '-m', mensaje],
        check=True, cwd=RAIZ,
    )


def mostrar_scores():
    print('\nHistorial de envíos y scores (puede tardar unos segundos en aparecer el más reciente):')
    subprocess.run(['kaggle', 'competitions', 'submissions', '-c', COMPETENCIA], cwd=RAIZ)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-m', '--mensaje', default='Envío automatizado', help='Mensaje descriptivo del envío')
    parser.add_argument('--no-regenerar', action='store_true', help='No regenerar submission.csv, usar el existente')
    args = parser.parse_args()

    if not args.no_regenerar:
        regenerar_submission()

    enviar(args.mensaje)
    mostrar_scores()
