"""
Genera submission.csv a partir del pipeline final entrenado sobre train.csv.

Es la misma lógica que las últimas celdas de Tratamiento.ipynb, extraída a un
script standalone para poder regenerar la submission sin abrir Jupyter (útil
para automatizar el envío a Kaggle, ver scripts/submit_kaggle.py).

Los hiperparámetros de Hist Gradient Boosting fueron encontrados con
GridSearchCV en Tratamiento.ipynb; si ese notebook se vuelve a correr y
cambian, deben actualizarse también aquí.
"""
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

import TransformadoresLocales as tfl

MEJORES_HIPERPARAMETROS = {'max_leaf_nodes': 15, 'max_iter': 300, 'learning_rate': 0.05, 'l2_regularization': 0.5}

# Sólo Piso y Lado son categóricas de verdad (texto). N_cabina, Age y los
# gastos quedan numéricas -> escaladas. Booleanas -> se pasan tal cual.
CAT_COLS = ['Piso', 'Lado']
NUM_COLS = ['GrupoSize', 'N_cabina', 'NFAbordo', 'RoomService', 'FoodCourt',
            'ShoppingMall', 'Spa', 'VRDeck', 'Gasto Total', 'Age']
BOOL_COLS = ['Solo', 'T-T', 'A_trappist', 'terricola', 'CryoSleep', 'VIP']


def construir_pipeline(hiperparametros=MEJORES_HIPERPARAMETROS):
    transformador_columnas = ColumnTransformer(
        transformers=[
            ('passenger_id_trans',   tfl.PassengerId_Transformer(),  ['PassengerId']),
            ('itinerario_trans',     tfl.Itinerario_Transformer(),   ['HomePlanet', 'Destination']),
            ('cabin_trans',          tfl.Cabin_Transformer(),        ['Cabin']),
            ('name_trans',           tfl.Name_Transformer(),         ['Name']),
            ('gastos_trans',         tfl.Gastos_Transformer(),       ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']),
            ('passthrough_directas', 'passthrough',                  ['CryoSleep', 'VIP', 'Age']),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform='pandas')

    codificador = ColumnTransformer(
        transformers=[
            ('ohe',       OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT_COLS),
            ('escalado',  StandardScaler(),                                            NUM_COLS),
            ('booleanas', 'passthrough',                                               BOOL_COLS),
        ],
        remainder='drop',
        verbose_feature_names_out=False,
    ).set_output(transform='pandas')

    return Pipeline(steps=[
        ('imputador',   tfl.Imputer_Transformer()),
        ('ingenieria',  transformador_columnas),
        ('codificador', codificador),
        ('modelo',      HistGradientBoostingClassifier(random_state=42, **hiperparametros)),
    ])


def main(data_dir='Data', salida='submission.csv'):
    train_data = pd.read_csv(f'{data_dir}/train.csv')
    test_data = pd.read_csv(f'{data_dir}/test.csv')

    X_full = train_data.drop('Transported', axis=1)
    y_full = train_data['Transported']

    pipeline_final = construir_pipeline()
    pipeline_final.fit(X_full, y_full)

    test_pred = pipeline_final.predict(test_data)

    submission = pd.DataFrame({
        'PassengerId': test_data['PassengerId'],
        'Transported': test_pred,
    })
    assert submission.shape[0] == test_data.shape[0]
    assert submission['Transported'].isnull().sum() == 0

    submission.to_csv(salida, index=False)
    print(f'{salida} generado ({submission.shape[0]} filas)')
    return salida


if __name__ == '__main__':
    main()
