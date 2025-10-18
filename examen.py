import numpy as npy
import matplotlib.pyplot as mpl
import sys
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QLineEdit, QTextEdit, QPushButton, QVBoxLayout, QComboBox, QTableWidget, QTableWidgetItem
)

# Aquí armo la tabla que se muestra en cada iteración del simplex. Uso strings para que se vea bonito en la interfaz.
def armar_tabla_simplex(tabla, cantidad_vars):
    texto_tabla = ""
    cantidad_restric = len(tabla) - 1
    # Encabezados para saber qué variable es cada columna
    encabezados = ["Z"] + [f"X{i+1}" for i in range(cantidad_vars)] + [f"S{i+1}" for i in range(cantidad_restric)] + ["LD"]
    separador = "+" + "-------+" * len(encabezados)
    texto_tabla += separador + "\n"
    texto_tabla += "| " + " | ".join(encabezados) + " |\n"
    texto_tabla += separador + "\n"
    # Aquí recorro cada fila y la formateo para que se vea bien
    for idx, fila in enumerate(tabla):
        nombre = "Z" if idx == 0 else f"R{idx}"
        valores = [f"{v:^6.4f}" for v in fila]
        texto_tabla += "| " + nombre.ljust(6) + " | " + " | ".join(valores) + " |\n"
    texto_tabla += separador + "\n"
    return texto_tabla

# Esta función hace el método simplex paso a paso. Aquí es donde se hacen las iteraciones y se va armando la tabla.
def simplex_paso_a_paso(objetivo, restricciones):
    salida = ""
    n_vars = len(objetivo)
    n_restric = len(restricciones)
    # Aquí armo la fila de la función objetivo y las restricciones con sus variables de holgura
    fila_objetivo = [-c for c in objetivo] + [0.0] * n_restric + [0.0]
    mat_re = [fila_objetivo]
    for idx, (coef, ld) in enumerate(restricciones):
        holgura = [0.0] * n_restric
        holgura[idx] = 1.0
        mat_re.append(list(coef) + holgura + [ld])
    salida += "--- Proceso Simplex Iniciado ---\n"
    paso = 0
    # Aquí empieza el ciclo de iteraciones. Mientras haya negativos en la fila Z, seguimos iterando.
    while min(mat_re[0][:-1]) < -1e-9:
        paso += 1
        salida += f"\n--- Iteración {paso} ---\n"
        salida += armar_tabla_simplex(mat_re, n_vars)
        # Busco la columna pivote (el más negativo en Z)
        columna_pivote = mat_re[0][:-1].index(min(mat_re[0][:-1]))
        salida += f"Entra: X{columna_pivote + 1}\n"
        maxi_raz = float('inf')
        fila_pivote = -1
        # Aquí busco la fila pivote con ayuda de la división y elijo el menor no negativo
        for i in range(1, len(mat_re)):
            coef = mat_re[i][columna_pivote]
            ld = mat_re[i][-1]
            if coef > 1e-9:
                razon = ld / coef
                if razon < maxi_raz:
                    maxi_raz = razon
                    fila_pivote = i
        if fila_pivote == -1:
            salida += "No hay solución acotada.\n"
            return salida
        salida += f"Sale: R{fila_pivote}\n"
        # Divido entre el mismo para obligarlo a 1
        pivote = mat_re[fila_pivote][columna_pivote]
        mat_re[fila_pivote] = [x / pivote for x in mat_re[fila_pivote]]
        # Hago ceros en la columna pivote en las demás filas
        for i in range(len(mat_re)):
            if i != fila_pivote:
                fac = mat_re[i][columna_pivote]
                mat_re[i] = [mat_re[i][j] - fac * mat_re[fila_pivote][j] for j in range(len(mat_re[0]))]
    salida += "\n--- Solución óptima encontrada ---\n"
    salida += armar_tabla_simplex(mat_re, n_vars)
    resultado_vars = [0.0] * n_vars
    # Aquí leo los valores finales de las variables básicas
    for j in range(n_vars):
        es_ba = [abs(mat_re[aaa][j] - 1.0) < 1e-9 for aaa in range(1, len(mat_re))]
        if sum(es_ba) == 1:
            fila_uno = es_ba.index(True) + 1
            resultado_vars[j] = mat_re[fila_uno][-1]
    z_final = mat_re[0][-1]
    salida += "\nFInde iteraciones:\n"
    salida += f"Z óptimo: {z_final:.4f}\n"
    for idx, val in enumerate(resultado_vars):
        salida += f"X{idx+1}: {val:.4f}\n"
    return salida

# Esta función se encarga de graficar la región factible y el óptimo usando matplotlib. Solo sirve para dos variables.
def graficar_region(objetivo, restricciones):
    eje_x = npy.linspace(0, 20, 400)
    colores = ['b', 'orange', 'g', 'r', 'purple']
    # Aquí dibujo cada restricción como una línea
    for idx, (coef, b) in enumerate(restricciones):
        a1, a2 = coef
        color = colores[idx % len(colores)]
        if a2 != 0:
            eje_y = (b - a1 * eje_x) / a2
            mpl.plot(eje_x, eje_y, color=color, label=f"Restricción {idx+1}")
        else:
            x_val = b / a1
            mpl.axvline(x=x_val, color=color, linestyle='--', label=f"Restricción {idx+1} (x1={x_val:.2f})")
    # Aquí busco los puntos de intersección entre restricciones
    puntos_interseccion = []
    n_rest = len(restricciones)
    for i in range(n_rest):
        for j in range(i+1, n_rest):
            coef1, b1 = restricciones[i]
            coef2, b2 = restricciones[j]
            matriz_coef = npy.array([coef1, coef2])
            vector_resultados = npy.array([b1, b2])
            try:
                interseccion = npy.linalg.solve(matriz_coef, vector_resultados)
                puntos_interseccion.append(interseccion)
            except npy.linalg.LinAlgError:
                pass # Si no se puede resolver, no hago nada
    # También agrego las intersecciones con los ejes
    for idx, (coef, b) in enumerate(restricciones):
        a1, a2 = coef
        if a1 != 0:
            puntos_interseccion.append(npy.array([b/a1, 0]))
        if a2 != 0:
            puntos_interseccion.append(npy.array([0, b/a2]))
    puntos_interseccion.append(npy.array([0,0]))
    # Ahora filtro los puntos que sí cumplen todas las restricciones
    factibles = []
    for punto in puntos_interseccion:
        x1, x2 = punto
        if x1 < -1e-8 or x2 < -1e-8:
            continue
        valido = True
        for (coef, b) in restricciones:
            if coef[0]*x1 + coef[1]*x2 - b > 1e-8:
                valido = False
                break
        if valido:
            factibles.append(punto)
    if len(factibles) < 3:
        print("No hay región factible.")
        return
    factibles = npy.array(factibles)
    centro = factibles.mean(axis=0)
    angulos = npy.arctan2(factibles[:,1]-centro[1], factibles[:,0]-centro[0])
    factibles = factibles[npy.argsort(angulos)]
    mpl.fill(factibles[:,0], factibles[:,1], 'lightgreen', alpha=0.5, label="Región factible")
    # Aquí calculo el óptimo y lo marco en el gráfico
    valores_z = [objetivo[0]*x1 + objetivo[1]*x2 for x1, x2 in factibles]
    idx_opt = npy.argmax(valores_z)
    optimo = factibles[idx_opt]
    z_opt = valores_z[idx_opt]
    mpl.scatter([optimo[0]], [optimo[1]], color="red", zorder=5)
    mpl.annotate(f"Óptimo ({optimo[0]:.2f}, {optimo[1]:.2f})\nZ={z_opt:.2f}", (optimo[0], optimo[1]), fontsize=12, color="red")
    mpl.xlabel("X1")
    mpl.ylabel("X2")
    mpl.title("Gráfico - Región factible y óptimo")
    mpl.xlim(0, eje_x[-1])
    mpl.ylim(0, eje_x[-1])
    mpl.grid(True)
    mpl.legend()
    mpl.show()

# Esta es la ventana principal, aquí armo toda la interfaz y conecto los botones con las funciones.
class VentanaTora(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Examen - Optimización Lineal")
        layout = QVBoxLayout()
        self.metodo_combo = QComboBox()
        self.metodo_combo.addItems(["Simplex Iterativo", "Método Gráfico"])
        layout.addWidget(QLabel("Elige el método:"))
        layout.addWidget(self.metodo_combo)
        self.fo_input = QLineEdit()
        layout.addWidget(QLabel("Función objetivo (coeficientes separados por espacio):"))
        layout.addWidget(self.fo_input)
        self.rest_input = QTextEdit()
        layout.addWidget(QLabel("Restricciones (una por línea, ej: 1 0 4 para x1 x2 <= 4):"))
        layout.addWidget(self.rest_input)
        self.show_data_btn = QPushButton("Mostrar datos ingresados")
        self.show_data_btn.clicked.connect(self.mostrar_datos)
        layout.addWidget(self.show_data_btn)
        self.table = QTableWidget()
        layout.addWidget(self.table)
        self.solve_btn = QPushButton("Resolver")
        self.solve_btn.clicked.connect(self.resolver)
        layout.addWidget(self.solve_btn)
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        layout.addWidget(QLabel("Resultados e iteraciones:"))
        layout.addWidget(self.result_text)
        self.setLayout(layout)

    # Aquí muestro los datos de las restricciones en la tabla para que el usuario los vea
    def mostrar_datos(self):
        restricciones = []
        for linea in self.rest_input.toPlainText().splitlines():
            partes = list(map(float, linea.split()))
            restricciones.append(partes)
        self.table.setRowCount(len(restricciones))
        self.table.setColumnCount(len(restricciones[0]) if restricciones else 0)
        for i, restriccion in enumerate(restricciones):
            for j, valor in enumerate(restriccion):
                self.table.setItem(i, j, QTableWidgetItem(str(valor)))

    # Este método se ejecuta cuando el usuario da clic en "Resolver"
    def resolver(self):
        metodo = self.metodo_combo.currentText()
        fo = list(map(float, self.fo_input.text().split()))
        restricciones = []
        for linea in self.rest_input.toPlainText().splitlines():
            partes = list(map(float, linea.split()))
            restricciones.append((partes[:-1], partes[-1]))
        if metodo == "Simplex Iterativo":
            resultado = simplex_paso_a_paso(fo, restricciones)
            self.result_text.setPlainText(resultado)
        elif metodo == "Método Gráfico":
            if len(fo) != 2:
                self.result_text.setPlainText("Error: El método gráfico solo admite 2 variables.")
                return
            for coefs, _ in restricciones:
                if len(coefs) != 2:
                    self.result_text.setPlainText("Error: Todas las restricciones deben tener exactamente 2 coeficientes.")
                    return
            self.result_text.setPlainText("Mostrando gráfica...")
            graficar_region(fo, restricciones)

# Aquí arranca la aplicación. Solo se ejecuta si corres el archivo directamente.
if __name__ == "__main__":
    aplicacion = QApplication(sys.argv)
    ventana_principal = VentanaTora()
    ventana_principal.show()
    sys.exit(aplicacion.exec_())
