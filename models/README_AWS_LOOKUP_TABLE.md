# AWS Lookup Table - End Model 202510

## Overview

This file contains pre-computed Poisson regression predictions for all curling game states. It is designed for AWS Lambda deployment where fast lookups are preferred over runtime computation.

## File Details

- **File**: `end_model_202510.json`
- **Size**: 8.06 MB (8,453,844 bytes)
- **Scenarios**: 17,080 pre-computed game states
- **Source Model**: `poisson_model_10_17_25.json` (verified sklearn model)

## Coverage

The lookup table covers all valid combinations of:

- **Ends**: 1 to 10
- **Score Differences**: -15 to +15 (31 values)
- **ELO Differences**: -300 to +300 in steps of 10 (61 values)

**Note**: End 1 only includes score_diff=0 (game always starts tied), resulting in 17,080 total scenarios instead of 18,910.

## JSON Structure

```json
{
  "end_scorediff_elodiff": [
    probs_with_hammer,
    probs_without_hammer, 
    [expected_with_hammer, expected_without_hammer]
  ]
}
```

### Example Entry

```json
"5_-2_100": [
  {
    "0": 0.3392,
    "1": 0.3667,
    "2": 0.1983,
    "3": 0.0715,
    "4": 0.0189,
    "5+": 0.0054
  },
  {
    "0": 0.4471,
    "1": 0.3599,
    "2": 0.1448,
    "3": 0.0389,
    "4": 0.0082,
    "5+": 0.0011
  },
  [1.0812, 0.8049]
]
```

This represents:
- **State**: End 5, down by 2, ELO advantage of +100
- **First dict**: Probabilities for team WITH hammer scoring 0, 1, 2, 3, 4, or 5+ points
- **Second dict**: Probabilities for opponent (flipped perspective: up by 2, ELO disadvantage of -100)
- **Array**: Expected points for [with_hammer, without_hammer]

## Usage in AWS Lambda

```python
import json

# Load once (outside handler for warm starts)
with open('end_model_202510.json') as f:
    lookup_table = json.load(f)

def lambda_handler(event, context):
    # Extract game state
    end_num = event['end']
    score_diff = event['score_diff']
    elo_diff = event['elo_diff']
    
    # Round ELO to nearest 10
    elo_diff_rounded = round(elo_diff / 10) * 10
    
    # Create lookup key
    state_key = f'{end_num}_{score_diff}_{elo_diff_rounded}'
    
    # Get pre-computed predictions
    if state_key in lookup_table:
        probs_hammer, probs_no_hammer, expected = lookup_table[state_key]
        
        return {
            'statusCode': 200,
            'body': json.dumps({
                'probabilities_with_hammer': probs_hammer,
                'probabilities_without_hammer': probs_no_hammer,
                'expected_points': expected
            })
        }
    else:
        return {
            'statusCode': 400,
            'body': json.dumps({'error': 'Invalid game state'})
        }
```

## Verification

The lookup table has been verified to produce **identical results** to the source model:

- ✅ 100% of random samples match source model (0 failures in 100 tests)
- ✅ All edge cases verified (start/end of game, extreme scores/ELOs)
- ✅ JSON structure validated
- ✅ Coverage confirmed (17,080 scenarios)

**Maximum difference**: < 1e-10 (machine precision only)

## Generation

Generated using:
- **Script**: `generate_aws_lookup_table.py`
- **Source**: `poisson_model_10_17_25.json` (sklearn-trained, converted from pickle)
- **Date**: October 2025
- **Verification**: `verify_aws_lookup_table.py`

## Advantages vs Coefficient-Only Model

| Aspect | Lookup Table | Coefficients Only |
|--------|--------------|-------------------|
| File Size | 8.06 MB | 417 bytes |
| Prediction Speed | Instant (dict lookup) | ~0.1ms (compute exp + PMF) |
| Flexibility | Fixed grid (10-point ELO increments) | Any ELO value |
| Update Process | Regenerate all 17K scenarios | Just save 6 numbers |
| Lambda Package | Larger | Minimal |
| Dependencies | None (just json) | None (math + json) |

## S3 Upload

```bash
aws s3 cp models/end_model_202510.json \
  s3://your-bucket/curling/processed/artifacts/end_model_202510.json
```

## Related Files

- `poisson_model_10_17_25.json` - Source model coefficients (417 bytes)
- `generate_aws_lookup_table.py` - Generation script
- `verify_aws_lookup_table.py` - Verification script
- `progressive_elo_2025.py` - Uses coefficient model for flexible predictions
