"""W&B's Table for the rehearsals, as strict as the real one (wandb 0.31.3, sdk/data_types/_dtypes.py): it knows the type of a value by its exact class,
so a subclass of str is no text to it, and a column takes only one type besides None. A row that does not fit raises TypeError."""


class Table:
    def __init__(self, columns, data=()):
        self.columns, self.data, self.kinds = columns, [], {}
        for row in data:
            self.add_data(*row)

    def add_data(self, *row):
        for name, x in zip(self.columns, row, strict=True):
            kind = 'number' if type(x) in (int, float) else type(x).__name__
            if x is not None and self.kinds.setdefault(name, kind) != kind:
                raise TypeError(f'Data row contained incompatible types: {name} holds {self.kinds[name]}, not {kind}')
        self.data.append(list(row))
