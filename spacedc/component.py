"""The building blocks every part of the model is made of.

Component_  A part of the model: Spacecraft_, Solar_Panels_, Fleet_ ...
            Its inputs come from its own section of the config, its results
            are declared with Output_, and its children are other components.
Output_     A labelled result: a property computed from the inputs, or a
            field the component fills in as the simulation runs.
Value_      A computed value that is not shown as a result (still readable
            by its dotted name, e.g. Spacecraft.Cost).
Record_     A labelled snapshot, e.g. what the fleet did in one month.

Every input and output gets a dotted name from where it sits in the tree,
e.g. Spacecraft.Solar_Panels.Mass.

Naming: Classes_, Methods_() and Functions_() end in an underscore;
Attributes do not. Every value is an array with one entry per Monte Carlo
sample, so one object holds every sample at once.
"""
import numpy as np

HOURS_PER_YEAR = 8760.0
HOURS_PER_MONTH = HOURS_PER_YEAR / 12
CELSIUS_TO_KELVIN = 273.15
STEFAN_BOLTZMANN = 5.670374419e-8          # W m^-2 K^-4


class Output_:
    """A labelled result of a component.

    Used as a decorator, the method computes the value the first time it is
    read (then it is cached) and its docstring is the description. Used on
    its own, it declares a field the component sets later.

    Basis says how the value scales with the fleet:
      spacecraft  for one (average) spacecraft; × spacecraft built = fleet total
      fleet       already a total for the whole fleet
      rack        a property of one rack
      intensive   a rate, ratio or price: the same however it is counted
    """

    def __init__(self, Label, Unit='', Description='', Basis='spacecraft'):
        self.Label, self.Unit, self.Description, self.Basis = Label, Unit, Description, Basis
        self.Method = None

    def __call__(self, method):
        self.Method = method
        self.Description = self.Description or ' '.join((method.__doc__ or '').split())
        return self

    def __set_name__(self, owner, name):
        self.Name = name

    def __get__(self, obj, owner):
        if obj is None:
            return self
        if self.Method is None:
            raise AttributeError(f'{owner.__name__}.{self.Name} has not been set yet')
        with np.errstate(all='ignore'):        # faulty samples give inf / NaN on purpose
            value = self.Method(obj)
        obj.__dict__[self.Name] = value         # cached: later reads skip this method
        return value

    def Meta_(self, suffix=''):
        return {'label': self.Label + suffix, 'unit': self.Unit,
                'description': self.Description, 'basis': self.Basis}


class Value_(Output_):
    """A cached computed value that is not listed as a result."""

    def __init__(self, method):
        super().__init__('')
        self(method)


class Component_:
    """A part of the model.

    Inputs    its section of the sampled config; every value there becomes an
              attribute (e.g. Solar_Panels.Area)
    Children  names of the child components, in display order
    Label     folder name when the config does not give one
    Suffix    added to the labels of every output below this component
    """
    Children = ()
    Label = ''
    Suffix = ''

    def __init__(self, Inputs=None):
        self.Inputs = Inputs
        if Inputs is not None:
            for name, value in Inputs.Values.items():
                setattr(self, name, value)

    @classmethod
    def Outputs_(cls):
        """Every Output_ declared on the class, in the order written."""
        found = {}
        for klass in reversed(cls.__mro__):
            for name, item in vars(klass).items():
                if isinstance(item, Output_) and not isinstance(item, Value_):
                    found[name] = item
        return list(found.values())

    def Variables_(self, prefix='', suffix=''):
        """Every input and output in this component and below it:
        {dotted name: (value, meta)}."""
        suffix = suffix or self.Suffix
        found = {}
        if self.Inputs is not None:
            for name, parameter in self.Inputs.Parameters.items():
                found[prefix + name] = (getattr(self, name), parameter.Meta)
        for output in self.Outputs_():
            if output.Method is not None or output.Name in self.__dict__:
                found[prefix + output.Name] = (getattr(self, output.Name), output.Meta_(suffix))
        for name in self.Children:
            found.update(getattr(self, name).Variables_(f'{prefix}{name}.', suffix))
        return found

    def Folders_(self, prefix=''):
        """Folder labels for this component and its children: {path: label}."""
        found = {}
        for name in self.Children:
            child = getattr(self, name)
            label = (child.Inputs.Label if child.Inputs is not None else '') or child.Label
            found[prefix + name] = label or name.replace('_', ' ').capitalize()
            found.update(child.Folders_(f'{prefix}{name}.'))
        return found


class Record_(Component_):
    """A labelled snapshot: its fields are Output_ declarations, set by keyword.
    Keywords that are not outputs are kept as plain attributes."""

    def __init__(self, **values):
        super().__init__()
        self.__dict__.update(values)
