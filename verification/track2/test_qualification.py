"""Test failure handling so absent evidence cannot become a passing metric."""
import json
import struct
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from .qualification import parse_stat,extract_stat,decode_packet,fpga,asic,board
from .cpu_reference import rails,LIMIT


class QualificationTests(unittest.TestCase):
    def test_stats_from_yosys_output(self):
        obj={'creator':'Yosys 0.33','modules':{'\\dut':{
            'num_cells':2,'num_cells_by_type':{'LUT6':2}}}}
        report=json.dumps(obj,indent=2)
        self.assertEqual(extract_stat('Checking module dut...\n'+report+'\nLongest topological path: length=5'),obj)

    def test_stats_output_reject_missing_malformed_or_ambiguous(self):
        for log in ('no statistics','{broken JSON}', '{"modules":{}}\n{"modules":{}}'):
            with self.assertRaises(ValueError):extract_stat(log)

    def test_stats_reject_missing_or_empty(self):
        for obj in ({},{'modules':{}},{'modules':{'\\dut':{'num_cells':0,'num_cells_by_type':{}}}},
                    {'modules':{'\\dut':{'num_cells':3,'num_cells_by_type':{'LUT6':2}}}}):
            with patch.object(Path,'read_text',return_value=json.dumps(obj)):
                with self.assertRaises((ValueError,KeyError)):parse_stat('stats.json','dut')

    def test_metadata_is_not_a_gate(self):
        obj={'modules':{'\\dut':{'num_cells':3,'num_cells_by_type':{'LUT6':2,'$scopeinfo':1}}}}
        with patch.object(Path,'read_text',return_value=json.dumps(obj)):
            self.assertEqual(parse_stat('stats.json','dut')['cells'],2)

    def packet(self):
        packet=bytearray(32);packet[:4]=b'XBT2'
        struct.pack_into('<BBHH',packet,4,1,1,16,768)
        struct.pack_into('<QQH',packet,12,200,192,16)
        for byte in packet[:31]:packet[31]^=byte
        return packet

    def test_packet(self):
        self.assertEqual(decode_packet(self.packet())['dot64_operations'],192)

    def test_packet_corruption(self):
        for index in range(32):
            packet=self.packet();packet[index]^=1
            with self.assertRaises(ValueError):decode_packet(packet)

    def test_failed_self_test_with_valid_checksum(self):
        packet=self.packet();packet[5]=0;packet[31]^=1
        with self.assertRaises(ValueError):decode_packet(packet)

    def test_missing_external_evidence_is_skipped(self):
        args=SimpleNamespace(liberty=None,port=None)
        with patch('verification.track2.qualification.tool',return_value=None):
            self.assertEqual(fpga(args,{})[0]['status'],'skipped')
        self.assertEqual(asic(args,{})[0]['status'],'skipped')
        self.assertEqual(board(args,{})[0]['status'],'skipped')

    def test_integer_oracle_rail_boundaries(self):
        for value in (-LIMIT,LIMIT,-2**31,2**32-1,-2048,2047,0):
            p,n=rails(value)
            self.assertEqual(p&n,0)
            self.assertEqual(sum((((p>>i)&1)-((n>>i)&1))*3**i for i in range(64)),value)


if __name__=='__main__':unittest.main()
