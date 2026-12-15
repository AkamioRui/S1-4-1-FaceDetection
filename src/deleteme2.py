
a = (2,3)
a = [x for x in range(5)][::1 if True else -1]
print(a)
a = [x for x in range(5)][::1 if False else -1]
print(a)

        