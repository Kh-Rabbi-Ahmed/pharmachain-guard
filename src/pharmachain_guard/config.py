import itertools
import os

QUICK = os.environ.get("QUICK") == "1"
OUT = os.environ.get("PCG_OUT", "results")
SEEDS = [0, 1, 2, 3, 4]
SEEDS_STAT = list(range(20))
K = 10
WIN = 180
MAXEP = 100
PAT = 10
BS = 128
NBOOT = 2000
ALPHA = 0.1
SPLIT_Q = (0.6, 0.8, 1.0)
ROLLING_ORIGINS = [(0.5, 0.6, 0.75), (0.6, 0.7, 0.85), (0.75, 0.85, 1.0)]
if QUICK:
    SEEDS = [0, 1]
    SEEDS_STAT = [0, 1, 2]
    MAXEP = 8
    PAT = 3
    NBOOT = 200

REQUIRED = ["country", "vendor", "sched", "deliv", "group", "mode", "qty", "value"]
DATE_COLUMNS = ["po_date", "pq_date", "sched", "deliv"]
NUMERIC_COLUMNS = ["qty", "value", "unit_price", "pack", "weight", "freight", "insurance"]
CATEGORICAL_COLUMNS = [
    "country", "managed_by", "fulfill_via", "inco", "mode", "group", "subclass", "vendor",
    "desc", "molecule", "brand", "dosage", "form", "site", "first_line", "po",
]
ALIAS = {'country': ['country'],
 'managed_by': ['managed_by'],
 'fulfill_via': ['fulfill_via'],
 'inco': ['vendor_inco_term', 'inco_term'],
 'mode': ['shipment_mode'],
 'po_date': ['po_sent_to_vendor_date'],
 'pq_date': ['pq_first_sent_to_client_date'],
 'sched': ['scheduled_delivery_date'],
 'deliv': ['delivered_to_client_date'],
 'group': ['product_group'],
 'subclass': ['sub_classification'],
 'vendor': ['vendor'],
 'desc': ['item_description'],
 'molecule': ['molecule_test_type'],
 'brand': ['brand'],
 'dosage': ['dosage'],
 'form': ['dosage_form'],
 'pack': ['unit_of_measure_per_pack'],
 'qty': ['line_item_quantity'],
 'value': ['line_item_value'],
 'unit_price': ['unit_price'],
 'site': ['manufacturing_site'],
 'po': ['po_so'],
 'first_line': ['first_line_designation'],
 'weight': ['weight_kilograms'],
 'freight': ['freight_cost_usd'],
 'insurance': ['line_item_insurance_usd']}

TUNED = {'xgb|reg|static': {'val_score': -0.41245769008374755, 'params': [150, 3, 0.03]},
 'xgb|clf|static': {'val_score': 0.17944697076706792, 'params': [300, 3, 0.03]},
 'rf|reg|static': {'val_score': -0.844859576350548, 'params': [400, 'None', 20]},
 'rf|clf|static': {'val_score': 0.17875264534736457, 'params': [400, 'None', 2]},
 'logistic|clf|static': {'val_score': 0.16876756957061545, 'params': [10]},
 'xgb|reg|hist': {'val_score': -0.009671063997161111, 'params': [150, 3, 0.03]},
 'xgb|clf|hist': {'val_score': 0.22847945489133228, 'params': [150, 4, 0.03]},
 'rf|reg|hist': {'val_score': 0.054050024805144314, 'params': [400, 8, 2]},
 'rf|clf|hist': {'val_score': 0.2068080445140466, 'params': [200, 16, 5]},
 'logistic|clf|hist': {'val_score': 0.17388387985059933, 'params': [0.01]}}

GRID = {
    "xgb": list(itertools.product([150, 300, 600], [3, 4, 6, 8], [0.03, 0.1])),
    "rf": list(itertools.product([200, 400], [8, 16, None], [2, 5, 20])),
    "logistic": [(x,) for x in (0.01, 0.1, 1, 10)],
}
if QUICK:
    GRID = {"xgb": GRID["xgb"][:3], "rf": GRID["rf"][:2], "logistic": GRID["logistic"][:2]}

CFG = {'full': {'g': 1, 't': 1, 'raw': 1, 'f': 's'},
 'full_h': {'g': 1, 't': 1, 'raw': 1, 'f': 'h'},
 'no_graph': {'g': 0, 't': 1, 'raw': 1, 'f': 's'},
 'no_temporal': {'g': 1, 't': 0, 'raw': 1, 'f': 's'},
 'mlp': {'g': 0, 't': 0, 'raw': 1, 'f': 's'},
 'mlp_hist': {'g': 0, 't': 0, 'raw': 1, 'f': 'h'},
 'mlp_histK': {'g': 0, 't': 0, 'raw': 1, 'f': 'hK'},
 'gru_h': {'g': 0, 't': 1, 'raw': 1, 'f': 'h'},
 'full_lstm': {'g': 1, 't': 1, 'raw': 1, 'f': 's', 'enc': 'lstm'},
 'full_tcn': {'g': 1, 't': 1, 'raw': 1, 'f': 's', 'enc': 'tcn'},
 'full_meanpool': {'g': 1, 't': 1, 'raw': 1, 'f': 's', 'enc': 'meanpool'},
 'full_gattr': {'g': 1, 't': 1, 'raw': 1, 'f': 's', 'gattr': True},
 'gcn_attr': {'g': 1, 't': 0, 'raw': 1, 'f': 'h', 'gattr': True}}

STAT_MODELS = [('full', 'nn', None),
 ('mlp_hist', 'nn', None),
 ('xgb_hist', 'xgb', 'h'),
 ('rf_hist', 'rf', 'h'),
 ('logistic_hist', 'logistic', 'h'),
 ('xgb_static', 'xgb', 's'),
 ('rf_static', 'rf', 's'),
 ('logistic_static', 'logistic', 's')]
