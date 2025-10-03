import numpy as np
import matplotlib.pyplot as plt

# Preliminary Data

viscosity = 1.8e-5       # Pa·s
g = 9.812
u_g = 0.009812
density_air = 0.001225   # kg/m^3
distance_plates = 6.36e-3  # m
u_distance_plates = 0.005    # uncertainty in plate distance
p = 101325              # Pa (atmospheric pressure)
b = 8.2e-3

# Oil density
V_po = np.array([4.4, 4.5, 5.3, 6.8, 7.2, 9.3, 9.4, 11.6, 13.9, 14.6, 16.9, 18.9]) * 1e-6  # m^3
m_po = np.array([3.40, 3.56, 3.95, 5.30, 5.57, 7.15, 7.36, 9.06, 10.89, 11.57, 13.38, 14.9]) * 1e-3 # kg
density_oil = np.mean(m_po / V_po)
u_density_oil = np.std(m_po / V_po)

### Measurements

# Measurements A.
s_without = (1/20)*1e-3   # m
t_without = np.array([47/30,54/30,36/30,39/30,45/30,28/30,49/30,69/30,63/30,44/30])

# Measurements X.

s_without_X = np.array([0.0002, 0.00105, 0.00030, 0.0013, 0.00050, 0.00080, 0.00080, 0.00065 , 0.00075, 0.00065 ,0.00030, 0.00050, 0.00030,0.00080, 0.00050 ])
t_without_X = np.array([9.17, 9.67, 6.33, 9.33, 9.63, 6.57, 7.83, 5.83, 6.4, 5.67, 4.63, 3.57, 5.27, 6.10, 3.80])

k_without = s_without_X/((1/20)*1e-3)

v_new_noE = (k_without*((1/20)*1e-3))/t_without_X

u_t_without = 1/30
v_noE = s_without / t_without
t_without = np.append(t_without,t_without_X)
v_noE = np.append(v_noE, v_new_noE)
u_v_noE = (v_noE / t_without) * u_t_without

#Measurements A.

s_with = (1/20)*1e-3      # m
t_with = np.array([42/30,31/30,44/30,37/30,39/30,14/30,15/30,16/30,18/30,36/30])

#Measurements X.

s_with_X = np.array([0.00045, 0.00030, 0.00040, 0.00040, 0.00035, 0.00025, 0.00025, 0.00030, 0.00065, 0.00060, 0.00035, 0.00025, 0.00020, 0.00030, 0.00020 ])
t_with_X = np.array([13.6, 13.53, 13.67, 12.37, 13.80, 12.63, 10.77, 14.67, 11.67, 16.03, 14.13, 10.37, 8.77, 11.80, 8.63 ])

k_with = s_with_X/((1/20)*1e-3)

v_new_E = (k_with*((1/20)*1e-3))/t_with_X

u_t_with = 1/30
v_E = s_with / t_with
t_with = np.append(t_with,t_with_X)
v_E = np.append(v_E, v_new_E)
u_v_E = (v_E / t_with) * u_t_with

voltage = 300

# Formula Definitions

def E(voltage):
    return voltage / distance_plates

E_field = E(voltage)    

def radius_corrected(speed_without):
    # initial uncorrected radius
    r0 = np.sqrt((9*viscosity*speed_without)/(2*g*(density_oil - density_air)))
    # Cunningham factor
    C = 1 + (b/(p*r0))    
    # corrected radius
    r = r0 / np.sqrt(C)
    return r, C

# Uncertainty in r, q

rel_u_r = np.sqrt((u_v_noE/(2*v_noE))**2 + (u_density_oil/(2*(density_oil - density_air)))**2)
u_r = radius_corrected(v_noE)[0] * rel_u_r

def charge_corrected(speed_without, speed_with, E_field):
    r, C = radius_corrected(v_noE)
    q = (6*np.pi*viscosity*r*(speed_without + speed_with))/(E_field * C)
    return q

u_q = np.sqrt( ( (charge_corrected(v_noE,v_E,E_field)/radius_corrected(v_noE)[0]) * u_r )**2 +
                   ( (6*np.pi*viscosity*radius_corrected(v_noE)[0]/E_field) * u_v_noE )**2 +
                   ( (6*np.pi*viscosity*radius_corrected(v_noE)[0]/E_field) * u_v_E )**2 )

e_estimate = 2e-19

# Assign integers n (roughly multiples of min charge)
q_min = np.min(charge_corrected(v_noE,v_E,E_field))
n = np.round(charge_corrected(v_noE,v_E,E_field) / q_min).astype(int)

# Fit slope through origin: q ≈ n * e
slope = np.sum(n * charge_corrected(v_noE,v_E,E_field)) / np.sum(n**2)
e_estimate = slope

# Plot with error bars
plt.figure(figsize=(6,4))
plt.errorbar(n, charge_corrected(v_noE,v_E,E_field), yerr=u_q, fmt='o', color="blue", ecolor="black", capsize=4,
             label="Measured droplets with uncertainty")
plt.plot(n, slope*n, color="red", label=f"Fit slope = {e_estimate:.2e} C")

plt.xlabel("Integer multiple n")
plt.ylabel("Charge q (C)")
plt.title("Millikan Oil Drop: Charge vs. Integer Multiple")
plt.legend()
plt.grid(True)
plt.show()

# Weighted least squares slope through origin
weights = 1 / u_q**2
numerator = np.sum(weights * n * charge_corrected(v_noE,v_E,E_field))
denominator = np.sum(weights * n**2)
e_estimate = numerator / denominator

# Uncertainty in slope
sigma_e = np.sqrt(1 / denominator)

print("Estimated elementary charge e =", e_estimate, "C")
print("Uncertainty σ_e =", sigma_e, "C")
print("Relative uncertainty =", sigma_e / e_estimate * 100, "%")