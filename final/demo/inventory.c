/* Small program for the live demo: the model has never seen this code. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct item { char name[32]; int qty; double price; };

static int cmp_price(const void *a, const void *b) {
    double d = ((const struct item *)a)->price - ((const struct item *)b)->price;
    return (d > 0) - (d < 0);
}

double total_value(const struct item *items, int n) {
    double sum = 0;
    for (int i = 0; i < n; i++) sum += items[i].qty * items[i].price;
    return sum;
}

int find_item(const struct item *items, int n, const char *name) {
    for (int i = 0; i < n; i++)
        if (strcmp(items[i].name, name) == 0) return i;
    return -1;
}

void restock(struct item *items, int n, int threshold, int amount) {
    for (int i = 0; i < n; i++)
        if (items[i].qty < threshold) items[i].qty += amount;
}

unsigned checksum(const char *s) {
    unsigned h = 5381;
    while (*s) h = h * 33 ^ (unsigned char)*s++;
    return h;
}

void print_report(const struct item *items, int n) {
    for (int i = 0; i < n; i++)
        printf("%-10s qty=%3d price=%7.2f id=%08x\n", items[i].name, items[i].qty,
               items[i].price, checksum(items[i].name));
    printf("total value: %.2f\n", total_value(items, n));
}

int main(int argc, char **argv) {
    struct item items[] = {{"bolts", 120, 0.10}, {"nuts", 80, 0.05}, {"gears", 4, 12.50},
                           {"springs", 9, 0.75}, {"motors", 2, 49.99}};
    int n = sizeof items / sizeof items[0];
    restock(items, n, 10, argc > 1 ? atoi(argv[1]) : 5);
    qsort(items, n, sizeof items[0], cmp_price);
    int g = find_item(items, n, "gears");
    if (g >= 0) items[g].price *= 0.9;
    print_report(items, n);
    return 0;
}
