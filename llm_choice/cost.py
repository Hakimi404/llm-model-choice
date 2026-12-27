"""What does a model cost, and when is an own server cheaper than an API?

All prices are arguments, because real prices change all the time. Look them up before you decide.

python -m llm_choice.cost --input-price 1 --output-price 4 --server-per-hour 2
"""

import argparse

HOURS_PER_MONTH = 730


def request_cost(input_tokens, output_tokens, input_price, output_price, cached_tokens=0, cached_price=None):
    """Prices are per million tokens. Tokens from the cache can have a lower price."""
    cached_price = input_price if cached_price is None else cached_price
    return ((input_tokens - cached_tokens) * input_price + cached_tokens * cached_price
            + output_tokens * output_price) / 1e6


def break_even(cost_per_request, server_per_hour):
    """Requests per month from which on a server that always runs is cheaper than the API."""
    return server_per_hour * HOURS_PER_MONTH / cost_per_request


def weights_gb(billion_parameters, bits=16):
    return billion_parameters * bits / 8


def cache_gb(layers, heads, head_size, context, parallel=1, bits=16):
    """Memory for the keys and values. `heads` are the key/value heads, which can be fewer than the others."""
    return 2 * layers * heads * head_size * context * parallel * bits / 8 / 1e9


def main():
    parser = argparse.ArgumentParser(description="Compare an API with an own server")
    parser.add_argument("--input-tokens", type=int, default=1500)
    parser.add_argument("--output-tokens", type=int, default=300)
    parser.add_argument("--input-price", type=float, required=True, help="per million tokens")
    parser.add_argument("--output-price", type=float, required=True, help="per million tokens")
    parser.add_argument("--server-per-hour", type=float, required=True)
    args = parser.parse_args()
    one = request_cost(args.input_tokens, args.output_tokens, args.input_price, args.output_price)
    limit = break_even(one, args.server_per_hour)
    print("1,000 requests over the API: {0:.2f}".format(1000 * one))
    print("Server for one month:        {0:,.0f}".format(args.server_per_hour * HOURS_PER_MONTH))
    print("The server is cheaper from {0:,.0f} requests per month ({1:.1f} per minute), if it can handle that many."
          .format(limit, limit / HOURS_PER_MONTH / 60))


if __name__ == "__main__":
    main()
