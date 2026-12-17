using System.IO;

namespace Practice6.Core;

internal sealed record ModelClass(string Id, string Name, string Origin);

internal static class ClassCatalog
{
    public static readonly ModelClass[] All =
    [
        new("ak", "АК обр. 1949 г.", "СССР"),
        new("aks", "АКС обр. 1949 г.", "СССР"),
        new("akm", "АКМ", "СССР"),
        new("akms", "АКМС", "СССР"),
        new("ak74", "АК-74", "СССР"),
        new("aks74", "АКС-74", "СССР"),
        new("aks74u", "АКС-74У", "СССР"),
        new("ak74m", "АК-74М", "Россия"),
        new("ak103", "АК-103", "Россия"),
        new("ak105", "АК-105", "Россия"),
        new("ak12", "АК-12", "Россия"),
        new("type56", "Type 56", "Китай"),
        new("type56-1", "Type 56-1", "Китай"),
        new("type56-2", "Type 56-2", "Китай"),
        new("mpi-km", "MPi-KM", "ГДР"),
        new("pm63", "PM md. 63", "Румыния"),
        new("pm65", "PM md. 65", "Румыния"),
        new("m70-fixed", "Zastava M70 с фиксированным прикладом", "Югославия"),
        new("m70ab2", "Zastava M70AB2", "Югославия"),
        new("tantal", "wz. 88 Tantal", "Польша"),
        new("beryl", "wz. 96 Beryl", "Польша"),
        new("rk62", "Valmet RK 62", "Финляндия"),
        new("amd65", "AMD-65", "Венгрия"),
        new("galil-arm", "IMI Galil ARM", "Израиль")
    ];

    public static ModelClass Get(string id) =>
        All.FirstOrDefault(model => model.Id == id)
        ?? throw new InvalidDataException($"Неизвестный класс в контрольной точке ({id}).");
}
