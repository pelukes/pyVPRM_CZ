import pickle

# Define literature-based parameters for your specific land cover mapping
# Note: Ensure the keys match the VPRM classes mapped in your copernicus_land_cover.yaml
vprm_parameters = {
    1: {'lambda': 0.152, 'par_0': 587.0, 'alpha': 0.198, 'beta': 0.589}, # Evergreen
    2: {'lambda': 0.178, 'par_0': 632.0, 'alpha': 0.211, 'beta': 1.104}, # Deciduous
    3: {'lambda': 0.165, 'par_0': 600.0, 'alpha': 0.205, 'beta': 0.850}, # Mixed forest
    4: {'lambda': 0.115, 'par_0': 450.0, 'alpha': 0.150, 'beta': 0.400}, # Shrub
    6: {'lambda': 0.105, 'par_0': 380.0, 'alpha': 0.140, 'beta': 1.200}, # Crop
    7: {'lambda': 0.130, 'par_0': 400.0, 'alpha': 0.160, 'beta': 0.900}, # Grass
}

# Save to disk
with open('./data/params/vprm_params.pkl', 'wb') as f:
    pickle.dump(vprm_parameters, f)
