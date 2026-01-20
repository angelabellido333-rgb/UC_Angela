#PROBLEMA DE UNIT COMMITMENT CON AGUA 
#rampas, almacenamiento y coste de vacío

import pandas as pd
from pyomo.environ import *
from pyomo.environ import value
from datetime import datetime, timedelta

from openpyxl import load_workbook
import time

#solver_elegido = 'cbc' #gratuito
solver_elegido= 'gurobi' #comercial
#tipo_modelo = 'mip' #variables binarias 
#tipo_modelo= 'rmip' #variables continuas de 0 a 1

archivo_datos = 'DatosParaBasicUC.xlsx'
archivo_hidro = 'ModeladoUCHidroBasic.xlsx'

#Leer datos del excel
df = pd.read_excel(archivo_datos, sheet_name='Demanda')
demanda = df['Demanda'].astype(float).tolist()

df_res = pd.read_excel(archivo_datos, sheet_name='RES')
df_res['Solar'] = df_res['Solar'].astype(str).str.replace(',', '.').astype(float)
df_res['Eólica'] = df_res['Eólica'].astype(str).str.replace(',', '.').astype(float)
renovables = (df_res['Solar'] + df_res['Eólica']).tolist()

df_termicas = pd.read_excel(archivo_datos, sheet_name='Térmicas')
for col in ['PotMax MW', 'PotMin MW', 'Coste arranque', 'Coste variable', 'Rampa subida (MW/CH)', 'Rampa bajada', 'Coste de vacío']:
    df_termicas[col] = df_termicas[col].astype(str).str.replace(',', '.').astype(float)

termicas = df_termicas.set_index('Térmicas').to_dict('index')
unidades = list(termicas.keys())
Pmax = [termicas[g]['PotMax MW'] for g in unidades]
Pmin = [termicas[g]['PotMin MW'] for g in unidades]
coste_arranque = [termicas[g]['Coste arranque'] for g in unidades]
coste_variable = [termicas[g]['Coste variable'] for g in unidades]
rampa_subida = [termicas[g]['Rampa subida (MW/CH)'] for g in unidades]
rampa_bajada = [termicas[g]['Rampa bajada'] for g in unidades]
coste_vacio = [termicas[g]['Coste de vacío'] for g in unidades]

df_hidro = pd.read_excel(archivo_hidro, sheet_name='ModeladoHidro_v2')
df_hidro['Aportaciones CuartoHorarias'] = df_hidro['Aportaciones CuartoHorarias'].astype(float)
cuartos = df_hidro['Cuarto de hora'].tolist()
perfil_unitario = df_hidro['Aportaciones CuartoHorarias'].tolist()
energia_total_hidro = df_hidro['Energía total'].iloc[0]
aportaciones_reales_MWh = [pu * energia_total_hidro for pu in perfil_unitario]
Pmax_hidro = df_hidro['Potencia máxima'].iloc[0]
Pmin_hidro = df_hidro['Potencia mínima'].iloc[0]

#Coste de la energía no servida
coste_no_servida = 10000  # penalización alta por cada MW no servido

df_final = pd.DataFrame()
df_final['Cuartohorario'] = range(len(demanda))

lista_escenarios = ['rmip', 'mip']

for tipo_modelo in lista_escenarios:
    print(f"--- Calculando escenario: {tipo_modelo} ---")

    #Crear modelo de optimización
    model = ConcreteModel()

    T = range(len(demanda))  # periodos de tiempo
    G = range(len(unidades))  # unidades térmicas
    H = range(1)  # unidad hidráulica

    #Conjuntos - Sets
    model.T = Set(initialize=T)
    model.G = Set(initialize=G)
    model.H = Set(initialize=H)

    #Parámetros
    model.demanda = Param(model.T, initialize={t: demanda[t] for t in T})

    model.renovables = Param(model.T, initialize={t: renovables[t] for t in T})
    model.vertido = Var(model.T, domain=NonNegativeReals)

    model.p = Var(model.G, model.T, domain=NonNegativeReals)  # potencia generada
    model.deltaP = Var(model.G, model.T, domain=NonNegativeReals) #Pg,t​=Pmin,g​+ΔPg,t​
    model.Pmax = Param(model.G, initialize={g: Pmax[g] for g in G})
    model.Pmin = Param(model.G, initialize={g: Pmin[g] for g in G})
    model.coste_arranque = Param(model.G, initialize={g: coste_arranque[g] for g in G})
    model.coste_variable = Param(model.G, initialize={g: coste_variable[g] for g in G})
    model.rampa_subida = Param(model.G, initialize={g: rampa_subida[g] for g in G})
    model.rampa_bajada = Param(model.G, initialize={g: rampa_bajada[g] for g in G})
    model.coste_vacio = Param(model.G, initialize={g: coste_vacio[g] for g in G})

    model.aportacion_MWh = Param(model.T, initialize={t: aportaciones_reales_MWh[t] for t in model.T})
    model.Pmax_hidro = Param(model.H, initialize={h: Pmax_hidro for h in H})
    model.Pmin_hidro = Param(model.H, initialize={h: Pmin_hidro for h in H})
    model.energia_total_hidro = Param(initialize=energia_total_hidro)
    model.p_hidro = Var(model.H, model.T, domain=NonNegativeReals)

    model.no_servida = Var(model.T, domain=NonNegativeReals)

    #Variables de decisión
    if tipo_modelo == 'mip':
        model.u = Var(model.G, model.T, domain=Binary)  # encendido/apagado
        model.y = Var(model.G, model.T, domain=Binary) #arranque
        model.z = Var(model.G, model.T, domain=Binary)  # parada
    else:
        # Relajar variables binarias a continuas [0, 1]
        model.u = Var(model.G, model.T, domain=UnitInterval)
        model.y = Var(model.G, model.T, domain=UnitInterval)
        model.z = Var(model.G, model.T, domain=UnitInterval)

    # Relación entre p y deltaP
    def relacion_p_rule(model, g, t):
        return model.p[g, t] == model.Pmin[g] * model.u[g, t] + model.deltaP[g, t]
    model.relacion_p = Constraint(model.G, model.T, rule=relacion_p_rule)

    #Restricciones
    #Balance de energía, generación = demanda
    def balance_rule(model, t):
        return sum(model.p[g, t] for g in model.G) + sum(model.p_hidro[h, t] for h in model.H) + model.renovables[t] - model.vertido[t] + model.no_servida[t] == model.demanda[t]
    model.balance = Constraint(model.T, rule=balance_rule)

    # Límites de potencia
    def limite_inferior(model, g, t):
        return model.deltaP[g, t] >= 0
    model.limite_inferior = Constraint(model.G, model.T, rule=limite_inferior)

    def limite_superior(model, g, t):
        return model.deltaP[g, t] <= model.u[g, t] * (model.Pmax[g] - model.Pmin[g])
    model.limite_superior = Constraint(model.G, model.T, rule=limite_superior)

    #Arranque y parada de unidades
    def estado_rule(model, g, t):
        if t == 0:
            return Constraint.Skip  # No hay t-1 en la primera hora
        return model.u[g, t] - model.u[g, t-1] == model.y[g, t] - model.z[g, t]
    model.estado = Constraint(model.G, model.T, rule=estado_rule)

    #Rampas de subida y bajada (al arrancar pueden tener cualquier valor)
    def rampa_subida_rule(model, g, t):
        if t == 0:
            return Constraint.Skip 
        return model.deltaP[g, t] - model.deltaP[g, t-1] <= model.rampa_subida[g]* model.u[g, t] + model.Pmax[g]* model.y[g, t]
    model.limite_rampa_subida = Constraint(model.G, model.T, rule=rampa_subida_rule)

    def rampa_bajada_rule(model, g, t):
        if t == 0:
            return Constraint.Skip 
        return model.deltaP[g, t-1] - model.deltaP[g, t] <= model.rampa_bajada[g]* model.u[g, t-1] + model.Pmax[g]* model.z[g, t]
    model.limite_rampa_bajada = Constraint(model.G, model.T, rule=rampa_bajada_rule)

    #Limite de potencia hidráulica
    def potencia_hidro_sup(model, h, t):
        return model.p_hidro[h, t] <= model.Pmax_hidro[h]
    model.potencia_hidro_sup = Constraint(model.H, model.T, rule=potencia_hidro_sup)

    def potencia_hidro_inf(model, h, t):
        return model.p_hidro[h, t] >= model.Pmin_hidro[h]
    model.potencia_hidro_inf = Constraint(model.H, model.T, rule=potencia_hidro_inf)

    def energia_acumulada_rule(model, t):
        gen_acumulada = sum(model.p_hidro[0, tau] for tau in model.T if tau <= t)
        aportacion_acumulada = sum(model.aportacion_MWh[tau] for tau in model.T if tau <= t)
        return gen_acumulada <= aportacion_acumulada
    model.restriccion_energia_acumulada = Constraint(model.T, rule=energia_acumulada_rule)

    # Activar el registro de duales
    model.dual = Suffix(direction=Suffix.IMPORT)

    #Función objetivo: minimizar costes
    def objective_rule(model):
        return sum(
            model.coste_variable[g] * model.p[g, t] +
            model.coste_arranque[g] * model.y[g, t] +
            model.coste_vacio[g] * model.u[g, t] +
            coste_no_servida * model.no_servida[t]
            for g in model.G for t in model.T
        )
    model.obj = Objective(rule=objective_rule, sense=minimize)

    if solver_elegido == 'cbc':
        solver = SolverFactory('cbc', executable=r"C:\Users\angel\bin\cbc.exe")
    else:
        solver = SolverFactory('gurobi')


    model.write('modelo.lp', io_options={'symbolic_solver_labels': True})
    inicio = time.time()
    if tipo_modelo == 'rmip':
        print("Resolviendo modelo RMIP...")
        result = solver.solve(model, tee=True, suffixes=['dual'])
    else:
        print("Resolviendo modelo MIP...")
        result = solver.solve(model, tee=True, suffixes=['dual'])
        # Fijar las variables binarias al valor óptimo encontrado y resolver en rmip
        for g in model.G:
            for t in model.T:
                if model.u[g, t].value is None:
                    model.u[g, t].set_value(0)
                if model.y[g, t].value is None:
                    model.y[g, t].set_value(0)
                if model.z[g, t].value is None:
                    model.z[g, t].set_value(0)
                model.u[g, t].fix(value(model.u[g, t]))
                model.y[g, t].fix(value(model.y[g, t]))
                model.z[g, t].fix(value(model.z[g, t]))
        result_lp = solver.solve(model, tee=False, suffixes=['dual'])
        model.solutions.load_from(result_lp)
        for g in model.G:
            for t in model.T:
                model.u[g, t].unfix()
                model.y[g, t].unfix()
                model.z[g, t].unfix()
        precios_marginales = []
        for t in model.T:
            dual_value = model.dual.get(model.balance[t], None)
            precios_marginales.append(abs(dual_value))
    fin = time.time()

    precios_marginales = [model.dual.get(model.balance[t], 0) for t in model.T]

    nombre_columna = f"Precio {tipo_modelo}"
    df_final[nombre_columna] = precios_marginales

nombre_archivo_salida = "Comparativa_Precios_Final.xlsx"
df_final.to_excel(nombre_archivo_salida, index=False)

print(f"Archivo generado: {nombre_archivo_salida}")

""""
    valor_objetivo = value(model.obj)
    tiempo_ejecucion = fin - inicio
    fecha_ejecucion = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if tipo_modelo == 'rmip':
        precios_marginales = [model.dual.get(model.balance[t], None) for t in model.T]

cuartohorarios = list(model.T)

# Diccionario
data = {
    "Cuartohorario": cuartohorarios,
    "Demanda (MW)": demanda,
    "Precio marginal (€/MW)": precios_marginales,
    "No servida (MW)": [value(model.no_servida[t]) for t in model.T],
    "Vertido (MW)": [value(model.vertido[t]) for t in model.T],
    "Hidro (MW)": [value(model.p_hidro[0, t]) for t in model.T],
    "Eólica (MW)": df_res['Eólica'].tolist(),
    "Solar (MW)": df_res['Solar'].tolist()
}

for g in model.G:
    data[f"Unidad {g} (MW)"] = [value(model.p[g, t]) for t in model.T]

df_resultados = pd.DataFrame(data)
archivo_excel = f"resultados_uc6_rampas_{solver_elegido}_{tipo_modelo}.xlsx"
df_resultados.to_excel(archivo_excel, sheet_name="Resultados", index=False)


df_info = pd.DataFrame({
    "Descripción": [
        "Valor función objetivo",
        "Tiempo de ejecución (segundos)",
        "Solver utilizado",
        "Tipo de modelo",
        "Fecha y hora"
    ],
    "Valor": [
        valor_objetivo,
        tiempo_ejecucion,
        solver_elegido,
        tipo_modelo,
        time.strftime("%Y-%m-%d %H:%M:%S")
    ]
})
with pd.ExcelWriter(archivo_excel, engine="openpyxl", mode="a") as writer:
    df_info.to_excel(writer, sheet_name="Resumen", index=False)

print(f"Archivo Excel generado: {archivo_excel}")
"""