''' Present an interactive function explorer with slider widgets.
There are 5 input parameters that the user can play with it
Use the ``bokeh serve`` command to run the example by executing:
    bokeh serve --show dac.py
at your command prompt. If default port is taken, you can specify
port using ' --port 5010' at the end of the bokeh command.
'''
import math
from scipy.integrate import solve_ivp
from bokeh.io import curdoc
from bokeh.layouts import column, row
from bokeh.models import Slider, Button, TabPanel, Tabs, Spacer
from bokeh.plotting import ColumnDataSource, figure
import numpy as np

# --------------------- Static Parameters    --------------------- #

b0 = 93 * (10**-5)  # 93      unit : 1/bars
deltH_0 = 95300  #               unit: j/mol 
T0 = 353.15  # reference temeperature to be used in the Toth isotherm   unit: kelvin
t_h0 = .37  # heterogeneity constant 
apha = 0.33
chi = 0.0
q_s0 = 3.40 # qs_var = q_s0 = 3.4 due to chi = 0 mol/kg
# R = 8.314* (10**3) # Universal gas constant - LPa/molK
Rg = .0821 # Universal gas constant in l-atm/mol/K
kT0 = 3.5 * (10 ** -2)  # used to compute kT for r_CO2... in mol/Kg-pa-sec
EaCO2 = 15200 # activation for KT -- J/mol
ps = 880.0 #
deltH_co2 = 75000.0  # calculate temeprature change   unit: jol/mol

R_constant = 8.314 # jol/kelvin-mol = m^3-pa/mol-kelvin

# ------------------ For Equation : Enegergy Ballance  -------------- #
pg = 1.87  # 
h = 13.8 # 
Cp_g = 846.0  # J/kgKelvin
Cp_s = 1500.0  # J/kgKelvin

# ------------------ ODE Repetitive Shortcut -------------- #
def cube(x):
    if 0<=x: return x**(1./3.)
    return -(-x)**(1./3.)

# ------------------ Equastions to calculate Rco2 -------------- #
def b(T): # will be called inside deriv
    b = b0 *(math.exp(((deltH_0 / (R_constant * T0)) * (T0 / T - 1))))
    return b

def t_h(T): # will be called inside  deriv
    t_h = t_h0 + (apha * (1 - (T0 / T)) )
    return (t_h)

# Calculate rco2_n (not ode)
def R_co2(T, c_co2, q):
    kn = kT0 * ( math.exp(( (-EaCO2) / (R_constant*T) )))
    b_var = b(T)
    t_var = t_h(T)
    rco2_1 = R_constant * T * c_co2 
    rco2_2 = ((1 - ((q / q_s0) ** (t_var))) ** (1 / t_var))
    rco2_3 = q / (b_var * q_s0)
    rco2 = kn * (rco2_1 * rco2_2 - rco2_3) 
    return rco2

"""
    Defines the 15 systems of differential equations for odes of DAC
    Arguments:
        y :  vector of the state variables:
                  y = all 15 states in 5 columns
        t :  time
        params :  vector of the parameters:
                  params = [V, T_in, c_co2_0, episl_r, volumetric_flow, Tw]
    
"""
LoverR = 2.5/20 # Straight from the paper - shallow bed, so L << R
def make_rhs(params):
    """Build the ODE right-hand side for fixed parameters.

    Everything that depends only on the inputs (bed geometry and the repeated
    constants) is computed once per solve instead of once per RHS call.
    """
    V, T_in, c_co2_0, episl_r, volumetric_flow, Tw = params

    ###############   -----  Parameters depend on Inputs  -----  ###############
    #------ LoverR = 2.5/20 # Straight from the paper - shallow bed, so L << R ----- #
    r = cube(V/(LoverR*math.pi))

    v0 = volumetric_flow / (math.pi *r*r )
    L = V / (math.pi * (r ** 2))
    deltZ = L / 5.0  # 5 boxes in total
    a_s = 150 #Straight from the paper
    theta = (1 - episl_r) * ps * Cp_s + episl_r * pg * Cp_g

    # ------------------ Repetitive Terms in Equastions  -------------- #
    temperature_constant = ((v0  * pg* Cp_g) / (theta * deltZ))
    temperature_constant2 = (1 - episl_r) * ps * deltH_co2 /theta
    temperature_constant3 = a_s * h /theta
    concentration_constant = v0 / (episl_r * deltZ)
    concentration_constant2 = (1 - episl_r) * ps/episl_r

    _R_co2 = R_co2

    def rhs(t, y):
        # ------------------ Set up the Differential Equastions -------------- #
        derivatives = []
        extend = derivatives.extend
        upstream_T, upstream_co2 = T_in, c_co2_0
        for i in range(0, 15, 3):
            T, co2, q = y[i], y[i + 1], y[i + 2]
            rate = _R_co2(T, co2, q)
            extend((
                temperature_constant * (upstream_T - T)
                + temperature_constant2 * rate + temperature_constant3 * (Tw - T),
                concentration_constant * (upstream_co2 - co2)
                - rate * concentration_constant2,
                rate,
            ))
            upstream_T, upstream_co2 = T, co2
        return derivatives

    return rhs


def deriv1(t, y, params):
    return make_rhs(params)(t, y)

# ------------------ User generated - Slider initial value -------------- #
V = .003  # volume
T_in= 298.0 # +273 ambient temperature, T_in ambient temperature,  also inlet temperature, in kelvin  unit: kelvin, depends on location
c_co2_0 = .016349 # mol/m^3    
episl_r = 0.3  # void
volumetric_flow = .01 # m^3/s
Tw = 293.0 # water temperature, utility

# ------------------ Initial Conditions to set up solve_ivp -------------- #
t0, tf = 0.0, 43200.0 # 12hrs
co2_initial = 0 
q_init_cond = 0
N = 25
tspan = np.linspace(t0, tf, N)
tf_desorb = 7200.0
tspan_desorb = np.linspace(t0, tf_desorb, N)
T_in_desorp = 348.0
c_co2_0_desorption = 1e-10
volumetric_flow_desorption = 8.333e-5
Tw_temp_desorption = 363.15


def solve_profiles(times, initial, params, inlet_q, atol):
    solution = solve_ivp(make_rhs(params), (times[0], times[-1]), initial,
                         t_eval=times, method="BDF", rtol=1e-5, atol=atol)
    if not solution.success:
        raise RuntimeError(solution.message)
    # Each time slice contains the inlet followed by the five bed sections.
    bed = solution.y.T.reshape(len(times), 5, 3)
    inlet = np.broadcast_to([params[1], params[2], inlet_q], (len(times), 1, 3))
    return np.concatenate([inlet, bed], axis=1)

## --------------------  Set up Sliders ------------------------- ##
V_slider = Slider(title="Volume of bed"+" (default: "+str(V*1000)+" L)", value=V*1000, start=1, end=5, step=1)
T_in_slider = Slider(title="Ambient temperature"+" (default: "+str(T_in)+" K)", value=T_in, start=285, end=310, step=1)
c_co2_0_slider = Slider(title="Inlet CO2 concentration"+" (default: "+str(c_co2_0)+" mol/m^3)", value=c_co2_0, start=0.0, end=0.03, step=0.005)
episl_r_slider = Slider(title="Porosity"+" (default: "+str(episl_r)+")", value=episl_r, start= .3, end= .5, step=.03)
volumetric_flow_slider = Slider(title="Inlet flow"+" (default: "+str(volumetric_flow)+")", value=volumetric_flow, start=.001, end=1, step=.005)
Tw_slider = Slider(title="Water temperature"+" (default: "+str(Tw)+" K)", value=Tw, start=293, end=310, step=1)
time_step = tspan[1] # since t_span[0] is 0
slider_time = Slider(title="Time Slider (s)", value=t0, start=t0, end=tf, step=time_step, width=300)

## --------------------  Map the discretized data with time ------------------------- #
def bed_positions():
    volume = V_slider.value / 1000  # The slider is in litres, the model uses m³.
    radius = cube(volume / (LoverR * math.pi))
    return np.linspace(0, volume / (math.pi * radius**2), 6)


def adsorption_profiles():
    params = [V_slider.value / 1000, T_in_slider.value, c_co2_0_slider.value,
              episl_r_slider.value, volumetric_flow_slider.value, Tw_slider.value]
    initial = [T_in_slider.value, co2_initial, q_init_cond] * 5
    return solve_profiles(tspan, initial, params, q_init_cond, 1e-8)


profiles = adsorption_profiles()
vec_Z = bed_positions()
L = vec_Z[-1]

## --------------------  Start Plotting ------------------------- ##
# Tools = "crosshair,pan,reset,undo,box_zoom, save,wheel_zoom",
Tools = "crosshair,reset,undo,box_zoom, save,wheel_zoom",

source_temperature = ColumnDataSource(data=dict(temp_x=vec_Z, temp_y=profiles[0, :, 0]))
plot_temperature = figure(height=370, width=400, title="Axial Profile of Column Temperature ",
              tools= Tools,
              x_range=[0, L], y_range=[292, 299])
plot_temperature.line('temp_x', 'temp_y',  line_width=3, source = source_temperature, line_alpha=0.6, color = "navy")
plot_temperature.xaxis.axis_label = "L (m)"
plot_temperature.yaxis.axis_label = "Temperature (K)"

source_co2 = ColumnDataSource(data=dict(co2_x=vec_Z, co2_y = profiles[0, :, 1]))
plot_co2 = figure(height=370, width=400, title="Axial Profile of Gas Phase CO2",
              tools=Tools,
              x_range=[0, L], y_range=[0, .03])
plot_co2.line('co2_x', 'co2_y',  line_width=3, source = source_co2, line_alpha=0.6, color = "navy")
plot_co2.xaxis.axis_label = "L (m)"
plot_co2.yaxis.axis_label = "Gaseous Concentration of CO2 (mol/m^3)"

source_q = ColumnDataSource(data=dict(q_x=vec_Z, q_y = profiles[0, :, 2]))
plot_q = figure(height=370, width=400, title="Axial profile of adsorbed CO2",
              tools=Tools,
              x_range=[0, L], y_range=[0, 1.2])
plot_q.line('q_x', 'q_y',  line_width=3, source = source_q, line_alpha=0.6, color = "navy")
plot_q.xaxis.axis_label = "L (m)"
plot_q.yaxis.axis_label = "CO2 Adsorbed (mol/kg)"

def display_adsorption(attr, old, new):
    frame = profiles[round(new / time_step)]
    source_temperature.data = dict(temp_x=vec_Z, temp_y=frame[:, 0])
    source_co2.data = dict(co2_x=vec_Z, co2_y=frame[:, 1])
    source_q.data = dict(q_x=vec_Z, q_y=frame[:, 2])


slider_time.on_change("value", display_adsorption)


def animate_update():
    next_time = slider_time.value + time_step
    slider_time.value = next_time if next_time <= tf else t0


def animate():
    global callback_id
    if animate_button.label == '► Play':

        animate_button.label = '❚❚ Pause'

        callback_id = curdoc().add_periodic_callback(animate_update, 1*450.0) # s to milliseconds conversion
    else:
        animate_button.label = '► Play'
        curdoc().remove_periodic_callback(callback_id)

## --------------------  Reset the values to default ------------------------- ##
def reset():
    slider_time.value = 0.0
    V_slider.value = 3
    T_in_slider.value = 298
    c_co2_0_slider.value = 0.016349 
    episl_r_slider.value = 0.30
    volumetric_flow_slider.value = 0.01
    Tw_slider.value = 293
    update_profiles("value", None, None)

reset_button = Button(label='Reset', width = 80)
reset_button.on_event('button_click', reset)


time_step_desorb = tspan_desorb[1]
#--------------------------- Set up Reverse Slider ------------------------------
slider_reverse_time = Slider(title=" Reverse Time Slider (s)", value=t0, start=t0, end=tf_desorb, step=time_step_desorb, width=300)
T_in_desorp_slider = Slider(title="Inlet temperature"+" (default: "+str(T_in_desorp)+" K)", value=T_in_desorp, start=285, end=365, step=1)
volumetric_flow_desorption_slider = Slider(title="Inlet flow"+" (default: "+str(volumetric_flow_desorption)+")", value=volumetric_flow_desorption, start=volumetric_flow_desorption, end=1, step=.005)
Tw_temp_desorption_slider = Slider(title="Water temperature"+" (default: "+str(Tw_temp_desorption)+" K)", value=Tw_temp_desorption, start=293, end=365, step=1)

def desorption_profiles():
    final_bed = profiles[-1, 1:, :]
    params = [V_slider.value / 1000, T_in_desorp_slider.value, c_co2_0_desorption,
              episl_r_slider.value, volumetric_flow_desorption_slider.value,
              Tw_temp_desorption_slider.value]
    return solve_profiles(tspan_desorb, final_bed.ravel(), params, final_bed[-1, 2], 1e-19)


reverse_profiles = desorption_profiles()
source_co2_desorption = ColumnDataSource(data=dict(reverse_x=vec_Z, reverse_y=reverse_profiles[0, :, 1]))
plot_desorption_co2 = figure(height=370, width=400, title="Desorption Process",
              tools= Tools,
              x_range=[0, L], y_range=[0, .03])
plot_desorption_co2.line('reverse_x', 'reverse_y',  line_width=3, source = source_co2_desorption, line_alpha=0.6, color = "red")
plot_desorption_co2.xaxis.axis_label = "L (m)"
plot_desorption_co2.yaxis.axis_label = "Desorption of CO2 (mol/m^3)"

source_temperature_reverse = ColumnDataSource(data=dict(temp_x_reverse=vec_Z, temp_y_reverse=reverse_profiles[0, :, 0]))
plot_temperature_reverse = figure(height=370, width=400, title="Axial Profile of Column Temperature ",
              tools= Tools,
              x_range=[0, L], y_range=[295, 310])
plot_temperature_reverse.line('temp_x_reverse', 'temp_y_reverse',  line_width=3, source = source_temperature_reverse, line_alpha=0.6, color = "navy")
plot_temperature_reverse.xaxis.axis_label = "L (m)"
plot_temperature_reverse.yaxis.axis_label = "Temperature (K)"

source_q_reverse = ColumnDataSource(data=dict(q_x_reverse=vec_Z, q_y_reverse = reverse_profiles[0, :, 2]))
plot_q_reverse = figure(height=370, width=400, title="Axial profile of desorpted CO2",
              tools=Tools,
              x_range=[0, L], y_range=[0, 1.2])
plot_q_reverse.line('q_x_reverse', 'q_y_reverse',  line_width=3, source = source_q_reverse, line_alpha=0.6, color = "navy")
plot_q_reverse.xaxis.axis_label = "L (m)"
plot_q_reverse.yaxis.axis_label = "CO2 Desorbed (mol/kg)"


def display_desorption(attr, old, new):
    frame = reverse_profiles[round(new / time_step_desorb)]
    source_temperature_reverse.data = dict(temp_x_reverse=vec_Z, temp_y_reverse=frame[:, 0])
    source_co2_desorption.data = dict(reverse_x=vec_Z, reverse_y=frame[:, 1])
    source_q_reverse.data = dict(q_x_reverse=vec_Z, q_y_reverse=frame[:, 2])


def update_reverse_data(attr, old, new):
    global reverse_profiles
    reverse_profiles = desorption_profiles()
    display_desorption(attr, old, slider_reverse_time.value)


def update_profiles(attr, old, new):
    global profiles, vec_Z
    profiles = adsorption_profiles()
    vec_Z = bed_positions()
    for plot in (plot_temperature, plot_co2, plot_q, plot_temperature_reverse,
                 plot_desorption_co2, plot_q_reverse):
        plot.x_range.end = vec_Z[-1]
    display_adsorption(attr, old, slider_time.value)
    update_reverse_data(attr, old, new)


slider_reverse_time.on_change("value", display_desorption)
for slider in (V_slider, T_in_slider, c_co2_0_slider, episl_r_slider, volumetric_flow_slider, Tw_slider):
    slider.on_change("value_throttled", update_profiles)
for slider in (T_in_desorp_slider, volumetric_flow_desorption_slider, Tw_temp_desorption_slider):
    slider.on_change("value_throttled", update_reverse_data)


def animate_reverse():
    global callback_id1
    if reverse_animate_button.label == '► Play':

        reverse_animate_button.label = '❚❚ Pause'

        callback_id1 = curdoc().add_periodic_callback(animate_update_reverse, 1*450.0) # s to milliseconds conversion
    else:
        reverse_animate_button.label = '► Play'
        curdoc().remove_periodic_callback(callback_id1)
        
def animate_update_reverse():
    next_time = slider_reverse_time.value + time_step_desorb
    slider_reverse_time.value = next_time if next_time <= tf_desorb else t0

reverse_animate_button = Button(label='► Play', width=80)
reverse_animate_button.on_event('button_click', animate_reverse)

animate_button = Button(label='► Play', width=80)
animate_button.on_event('button_click', animate)

## --------------------  Set up gridplot layout ------------------------- ##
top_page_spacer = Spacer(height = 20)
left_page_spacer = Spacer(width = 20)



constant_slider = (column (V_slider , episl_r_slider))
inputs_reaction = (column(T_in_slider, c_co2_0_slider, volumetric_flow_slider, Tw_slider, slider_time,))
inputs_button = row( animate_button, reset_button)

inputs = column(inputs_reaction, inputs_button)

reverse_slider = (column (slider_reverse_time, T_in_desorp_slider , volumetric_flow_desorption_slider, Tw_temp_desorption_slider))
reverse_button = (row(reverse_animate_button))
reverse_process =(column(reverse_slider, reverse_animate_button, plot_desorption_co2))

column1 = row(left_page_spacer, column(top_page_spacer, constant_slider, inputs, plot_q))
column2 = row(left_page_spacer, column(top_page_spacer, plot_co2, plot_temperature))
column3 = row(left_page_spacer, column(top_page_spacer, reverse_process))
column4 = row(left_page_spacer, column(plot_q_reverse, plot_temperature_reverse))
# grid = gridplot([[column1, column2, column3, column4]])
grid = row(column1, column2, column3, column4)
# grid = gridplot([[constant_slider, inputs, plot_q], [plot_co2, plot_temperature], [reverse_process]])

tab1 =TabPanel(child= grid, title="Direct Air Capture")
# tab1 =TabPanel(child= grid, title="Desktop")
# tab2 =TabPanel(child=column(plot_co2, inputs_button,  row( inputs_reaction, height=450)), title="Phone")
tabs = Tabs(tabs = [tab1])


curdoc().add_root(tabs)
curdoc().title = "Direct Air Capture"
