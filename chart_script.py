import matplotlib
matplotlib.use('Agg') # Use Agg backend for non-interactive saving
import matplotlib.pyplot as plt
import pandas as pd # Often useful for plotting

# Data provided from the application (may be empty if JSON extraction failed):
chart_type_data = 'bar'
x_data = []
y_data = []
labels_data = ['A', 'B', 'C']
values_data = [10, 20, 15]

# User-generated chart code starts below (should handle potentially empty data vars and use Matplotlib ONLY):
import matplotlib.pyplot as plt
plt.bar([1,2,3], [4,5,6])
plt.savefig('test.png')