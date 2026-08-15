"""
Transformadores locales para el pipeline de Spaceship Titanic.

Cada transformador encapsula la lógica de feature engineering descubierta
durante el análisis exploratorio (ver Analisis_Exploratorio.ipynb) para una
columna (o grupo de columnas) del dataset original.

Regla de diseño: cualquier estadístico que dependa de la distribución de los
datos (medianas, cuantiles, frecuencias) se aprende en fit() y se guarda como
atributo con sufijo '_'. transform() sólo aplica esos valores ya aprendidos.
Esto evita fuga de datos entre train y test: el pipeline se ajusta una sola
vez sobre train y las mismas estadísticas se reutilizan sobre test.
"""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

LABEL_GASTOS = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']


class PassengerId_Transformer(BaseEstimator, TransformerMixin):
    """Extrae GrupoId, GrupoSize y Solo a partir de PassengerId (formato gggg_pp).

    No requiere fit: el tamaño de grupo de un pasajero se calcula a partir de
    su propio conjunto de datos (train o test), no de estadísticas aprendidas.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        data: pd.DataFrame = X.copy()
        data[['GrupoId', 'subId']] = data['PassengerId'].str.split('_', expand=True).astype(int)
        data['GrupoSize'] = data.groupby('GrupoId')['GrupoId'].transform('count')
        data['Solo'] = (data['GrupoSize'] == 1).astype(int)

        return data.drop(['PassengerId', 'subId'], axis=1)

    def get_feature_names_out(self, input_features=None):
        return ['GrupoId', 'GrupoSize', 'Solo']


class Itinerario_Transformer(BaseEstimator, TransformerMixin):
    """Deriva variables booleanas de itinerario a partir de HomePlanet/Destination."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        data = X.copy()

        data['T-T'] = (data['HomePlanet'] == 'Earth') & (data['Destination'] == 'TRAPPIST-1e')
        data['A_trappist'] = (data['Destination'] == 'TRAPPIST-1e')
        data['terricola'] = (data['HomePlanet'] == 'Earth')

        return data.drop(['HomePlanet', 'Destination'], axis=1)

    def get_feature_names_out(self, input_features=None):
        return ['T-T', 'A_trappist', 'terricola']


class Cabin_Transformer(BaseEstimator, TransformerMixin):
    """Descompone Cabin en Piso/N_cabina/Lado.

    N_cabina se deja como número crudo en vez de agruparse en zonas con
    cortes fijos a mano: un modelo basado en árboles puede encontrar sus
    propios cortes sobre N_cabina, y los modelos lineales igual reciben la
    columna ya escalada. Menos código, y una columna categórica menos que
    codificar.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        data = X.copy()

        data[['Piso', 'N_cabina', 'Lado']] = data['Cabin'].str.split('/', expand=True)
        data['N_cabina'] = data['N_cabina'].astype(int)

        return data.drop('Cabin', axis=1)

    def get_feature_names_out(self, input_features=None):
        return ['Piso', 'N_cabina', 'Lado']


class Name_Transformer(BaseEstimator, TransformerMixin):
    """Cuenta cuántos pasajeros comparten apellido (proxy de familiares a bordo).

    La frecuencia de apellidos se aprende en fit() sobre el set de entrenamiento.
    En transform(), los apellidos no vistos en fit (o pasajeros sin nombre) se
    tratan como si viajaran solos (NFAbordo=1), evitando así fuga de información
    de test hacia el conteo de frecuencias.
    """

    def fit(self, X, y=None):
        apellidos = X['Name'].str.split(' ', expand=True)[1]
        self.apellido_count_ = apellidos.value_counts()
        return self

    def transform(self, X):
        data: pd.DataFrame = X.copy()

        apellido = data['Name'].str.split(' ', expand=True)[1]
        data['NFAbordo'] = apellido.map(self.apellido_count_).fillna(1).astype(int)

        return data.drop(['Name'], axis=1)

    def get_feature_names_out(self, input_features=None):
        return ['NFAbordo']


class Gastos_Transformer(BaseEstimator, TransformerMixin):
    """Agrega 'Gasto Total' a los 5 canales de gasto (que se conservan crudos).

    Los 5 canales originales (RoomService, FoodCourt, ShoppingMall, Spa,
    VRDeck) se dejan intactos en vez de colapsarlos en un único indicador,
    ya que cada canal puede pesar distinto sobre la variable objetivo. Sólo
    se agrega el total como columna adicional, porque una suma aporta
    información que el modelo no puede reconstruir fácilmente por sí solo.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        data: pd.DataFrame = X.copy()
        data['Gasto Total'] = data[LABEL_GASTOS].sum(axis=1, skipna=False)
        return data

    def get_feature_names_out(self, input_features=None):
        return LABEL_GASTOS + ['Gasto Total']


class Imputer_Transformer(BaseEstimator, TransformerMixin):
    """Imputa los valores faltantes del dataset original.

    Todas las estadísticas (medianas, umbral de VIP) se calculan en fit() sobre
    los datos de entrenamiento y se reutilizan en transform(), tanto para train
    como para test, evitando que las estadísticas de test se filtren al modelo.
    """

    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns)

        gasto_total = X[LABEL_GASTOS].sum(axis=1, skipna=False)

        self.age_median_ = X['Age'].median()
        self.vip_threshold_ = gasto_total.quantile(0.95)

        # Medianas de gasto calculadas después de poner en 0 a dormidos/menores,
        # que es el mismo criterio que se aplicará en transform().
        gastos_ceros = X[LABEL_GASTOS].copy()
        cryosleep_o_menor = (X['CryoSleep'] == True) | (X['Age'] <= 15)
        gastos_ceros.loc[cryosleep_o_menor, :] = 0
        self.gasto_medianas_ = gastos_ceros.median()

        return self

    def transform(self, X):
        data: pd.DataFrame = X.copy()

        # Itinerario desconocido -> nueva categoría
        data['HomePlanet'] = data['HomePlanet'].fillna('Desconocido')
        data['Destination'] = data['Destination'].fillna('Desconocido')

        # Cabina desconocida -> nueva categoría (Piso/Lado 'X', N_cabina 0)
        data['Cabin'] = data['Cabin'].fillna('X/0000/X')

        # Edad: mediana aprendida en fit
        data['Age'] = data['Age'].fillna(self.age_median_)

        # Nombre: no se imputa, Name_Transformer ya maneja los nulos (NFAbordo=1)

        # CryoSleep: si no gastó nada probablemente dormía; si gastó, estaba despierto.
        # (paréntesis explícitos: '==' tiene menor precedencia que '&' en pandas,
        # así que sin ellos el filtro de nulos queda anulado silenciosamente)
        gasto_total = data[LABEL_GASTOS].sum(axis=1, skipna=False)
        sin_gasto = (gasto_total == 0) & data['CryoSleep'].isnull()
        con_gasto = (gasto_total != 0) & data['CryoSleep'].isnull()
        data.loc[sin_gasto, 'CryoSleep'] = True
        data.loc[con_gasto, 'CryoSleep'] = False
        data['CryoSleep'] = data['CryoSleep'].astype(bool)

        # VIP: umbral de gasto (percentil 95) aprendido en fit
        vip_nulo = data['VIP'].isnull()
        data.loc[(gasto_total >= self.vip_threshold_) & vip_nulo, 'VIP'] = True
        data.loc[(gasto_total < self.vip_threshold_) & vip_nulo, 'VIP'] = False
        data['VIP'] = data['VIP'].astype(bool)

        # Gastos: 0 para dormidos y menores de 15, el resto con la mediana aprendida
        cryosleep_o_menor = (data['CryoSleep'] == True) | (data['Age'] <= 15)
        data.loc[cryosleep_o_menor, LABEL_GASTOS] = 0
        for col in LABEL_GASTOS:
            data[col] = data[col].fillna(self.gasto_medianas_[col])

        return data

    def get_feature_names_out(self, input_features=None):
        # No agrega ni quita columnas, sólo imputa valores.
        return self.feature_names_in_
