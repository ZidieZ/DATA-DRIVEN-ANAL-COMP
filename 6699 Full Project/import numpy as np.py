import numpy as np
import matplotlib.pyplot as plt

# Define the polynomial function
def f(x):
    return (52.35 * x**6 - 110.61 * x**5 + 33.90 * x**4 +
            63.49 * x**3 - 50.46 * x**2 + 11.33 * x)

# Create x values (domain adjusted to capture interesting behavior)
x = np.linspace(-0.5, 1.5, 1000)

# Compute corresponding y values
y_f = f(x)
y_line = x

# Plot both curves
plt.plot(x, y_f, label=r'$f(x) \approx 52.35x^6 - 110.61x^5 + 33.90x^4 + 63.49x^3 - 50.46x^2 + 11.33x$')
plt.plot(x, y_line, '--', label=r'$y = x$')

# Add labels, title, legend, and grid
plt.xlabel('x')
plt.ylabel('y')
plt.title('Plot of $f(x)$ and $y = x$')
plt.legend()
plt.grid(True)

# Display the plot
plt.show()
