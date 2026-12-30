"""Run after prepare_demo.py with python -m unittest test_delivery_api."""
import unittest
from fastapi.testclient import TestClient
from api.main import app


class DeliveryTests(unittest.TestCase):
    order = dict(customer_city='Mysuru', product_category='Books',
                 product_weight_kg=1, discount_pct=0, courier_partner='Local',
                 promised_delivery_days=1, warehouse_zone='North', payment_mode='COD')

    def test_prediction_contract(self):
        with TestClient(app) as client:
            for discount in (0, 100):
                response = client.post('/predict', json=dict(self.order, discount_pct=discount))
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertIn(result['prediction'], (0, 1))
                self.assertIs(result['is_delayed'], bool(result['prediction']))

    def test_bad_orders(self):
        with TestClient(app) as client:
            for field, value in [('customer_city', '  '), ('discount_pct', 101),
                                 ('product_weight_kg', -1), ('promised_delivery_days', 0)]:
                with self.subTest(field=field):
                    response = client.post('/predict', json={**self.order, field: value})
                    self.assertEqual(response.status_code, 422)
                    self.assertEqual(response.json()['detail'][0]['loc'][-1], field)


if __name__ == '__main__':
    unittest.main()
