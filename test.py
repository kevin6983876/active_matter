import matplotlib.pyplot as plt

plt.rcParams.update({"text.usetex": True})
fig, ax = plt.subplots()
ax.text(0.5, 0.5, r"$\sum \alpha$", ha="center")
plt.savefig("test_latex.png")
print("Success!")