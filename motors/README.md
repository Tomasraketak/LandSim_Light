# The landing motor

Empty = the built-in `long` motor (120 N, 2.61 s, 222 N·s). `nominal.json`, written by

```
python motor_curve.py install my_static_fire.csv --propellant 0.281
```

replaces it everywhere: campaigns, GUI, `landsim_api.py`, `landsim_export.py` and the
flight tables. Keep the raw measurement next to it.
