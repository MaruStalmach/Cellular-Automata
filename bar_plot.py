import matplotlib.pyplot as plt
import matplotlib
import numpy as np


font = {'family' : 'Lucida Console',
        'weight' : 'bold',
        'size'   : 30}

matplotlib.rc('font', **font)

data_antib_nocal = [0.223,0.201,0.213,0.171,0.161]
data_antib_cal = [0.158,0.162,0.2,0.197,0.166]
data_control_nocal = [0.164,0.155,0.224,0.156,0.192]
data_control_cal = [0.17,0.18,0.14,0.187,0.168]

groups = ("Antybiotyk","Kontrolne")

fig, ax = plt.subplots(layout='constrained')

data = {
    'Przed Kalibracją' : (np.mean(data_control_nocal), np.mean(data_antib_nocal)),
    'Po Kalibracji' : (np.mean(data_control_cal), np.mean(data_antib_cal))
}

res = ax.grouped_bar(data, tick_labels=groups, group_spacing=1)

for container in res.bar_containers:
    ax.bar_label(container, padding=3)
    
ax.set_ylabel('Średnie RMSE')
ax.set_title('Wyniki Kalibracji')
ax.legend(loc='upper left', ncols=2)
ax.set_ylim(0, 0.25)

plt.show()